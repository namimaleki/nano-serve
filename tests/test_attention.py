"""Tests for my attention (nanoserve/model/attention.py).

Run: pytest tests/test_attention.py
"""

import pytest
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention

from nanoserve.model.attention import Attention
from nanoserve.model.config import MODEL, REVISION, load_config, model_file
from nanoserve.model.rope import RotaryEmbedding

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def layer0_weights(dtype=torch.float32):
    """The real attention weights from layer 0, named the way my module names them."""
    prefix = "model.layers.0.self_attn."
    with safe_open(model_file("model.safetensors"), "pt") as f:
        return {k[len(prefix):]: f.get_tensor(k).to(dtype)
                for k in f.keys() if k.startswith(prefix)}


def make_attention(device="cpu", dtype=torch.float32):
    c = load_config()
    attn = Attention(c.hidden_size, c.num_heads, c.num_kv_heads)
    attn.load_state_dict(layer0_weights(dtype))
    return attn.to(device=device, dtype=dtype)


def angles(batch, tokens, device="cpu", dtype=torch.float32):
    """RoPE cos and sin for positions 0, 1, 2, ..."""
    c = load_config()
    rope = RotaryEmbedding(c.head_dim, c.rope_theta).to(device)
    positions = torch.arange(tokens, device=device).expand(batch, tokens)
    return rope(positions, dtype)


def run(attn, x):
    cos, sin = angles(x.shape[0], x.shape[1], x.device, x.dtype)
    return attn(x, cos, sin)


# --- Setup ---

def test_weights_load_with_matching_names_and_shapes():
    # load_state_dict fails if a name or shape doesn't match the weight file,
    # or if anything is missing or extra (like a bias on o_proj).
    attn = make_attention()
    assert attn.q_proj.bias is not None
    assert attn.o_proj.bias is None


def test_output_shape():
    attn = make_attention()
    x = torch.randn(2, 5, 896)
    assert run(attn, x).shape == (2, 5, 896)


# --- Looking back, never forward ---

@torch.no_grad()
def test_tokens_cannot_see_the_future():
    torch.manual_seed(0)
    attn = make_attention()
    x = torch.randn(1, 6, 896)
    changed = x.clone()
    changed[:, 4:] = torch.randn(1, 2, 896)  # change only the last 2 tokens
    # The first 4 tokens can't see tokens 4 and 5, so they shouldn't change.
    torch.testing.assert_close(run(attn, changed)[:, :4], run(attn, x)[:, :4])


@torch.no_grad()
def test_tokens_can_see_the_past():
    torch.manual_seed(0)
    attn = make_attention()
    x = torch.randn(1, 6, 896)
    changed = x.clone()
    changed[:, 0] = torch.randn(896)  # change only the first token
    # Every later token looks back at token 0, so they should all change.
    difference = (run(attn, changed) - run(attn, x))[0, 1:].abs().amax(dim=-1)
    assert torch.all(difference > 1e-3)


@torch.no_grad()
def test_first_token_only_sees_itself():
    # Token 0 can only look at itself, so all its weight goes on its own value.
    # Its output is then just o_proj of its value, copied to each group of 7 heads.
    torch.manual_seed(0)
    attn = make_attention()
    x = torch.randn(1, 3, 896)

    v = attn.v_proj(x[:, 0]).view(1, 2, 64)          # 2 value heads
    v = v.repeat_interleave(7, dim=1).reshape(1, 896)  # one copy per query head
    torch.testing.assert_close(run(attn, x)[:, 0], attn.o_proj(v))


@torch.no_grad()
def test_each_prompt_is_separate():
    torch.manual_seed(0)
    attn = make_attention()
    x = torch.randn(2, 4, 896)
    both = run(attn, x)
    torch.testing.assert_close(both[:1], run(attn, x[:1]))
    torch.testing.assert_close(both[1:], run(attn, x[1:]))


# --- Compare with Hugging Face ---

@torch.no_grad()
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_matches_hugging_face(device, dtype):
    hf_config = AutoConfig.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    hf_config._attn_implementation = "eager"  # the plain version, step by step
    theirs = Qwen2Attention(hf_config, layer_idx=0)
    theirs.load_state_dict(layer0_weights(dtype))
    theirs = theirs.to(device=device, dtype=dtype)
    mine = make_attention(device, dtype)

    torch.manual_seed(0)
    batch, tokens = 2, 37
    x = torch.randn(batch, tokens, 896, device=device).to(dtype)
    cos, sin = angles(batch, tokens, device, dtype)

    # Hugging Face's plain version needs the causal mask passed in: 0 where a
    # token may look, and a huge negative number where it may not.
    mask = torch.zeros(tokens, tokens, device=device, dtype=dtype)
    future = torch.ones(tokens, tokens, dtype=torch.bool, device=device).triu(1)
    mask = mask.masked_fill(future, torch.finfo(dtype).min)[None, None]

    expected, _ = theirs(x, (cos, sin), attention_mask=mask)
    torch.testing.assert_close(mine(x, cos, sin), expected)
