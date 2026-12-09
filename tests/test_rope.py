"""Tests for my RoPE (nanoserve/model/rope.py).

Run: pytest tests/test_rope.py
"""

import math

import pytest
import torch
from transformers import AutoConfig
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2RotaryEmbedding,
    apply_rotary_pos_emb,
)

from nanoserve.model.config import MODEL, REVISION, load_config
from nanoserve.model.rope import RotaryEmbedding, apply_rope, rotate_half

HEAD_DIM = 64
THETA = 1_000_000.0


def rotate(x, positions):
    """Rotate x the way attention will: work out cos and sin, then apply them."""
    cos, sin = RotaryEmbedding(HEAD_DIM, THETA)(positions, x.dtype)
    return apply_rope(x, cos, sin)


# --- The speeds ---

def test_speeds():
    speeds = RotaryEmbedding(HEAD_DIM, THETA).speeds
    assert speeds.shape == (32,)  # one per pair
    assert speeds[0] == 1
    assert speeds[-1].item() == pytest.approx(THETA ** (-62 / 64))
    assert torch.all(speeds[1:] < speeds[:-1])  # each pair slower than the last


def test_speeds_are_not_in_the_weight_file():
    assert "speeds" not in RotaryEmbedding(HEAD_DIM, THETA).state_dict()


def test_cos_and_sin_shapes():
    cos, sin = RotaryEmbedding(HEAD_DIM, THETA)(torch.arange(10)[None], torch.bfloat16)
    assert cos.shape == sin.shape == (1, 10, HEAD_DIM)
    assert cos.dtype == sin.dtype == torch.bfloat16


# --- The rotation ---

def test_rotate_half():
    # pairs are (1, 3) and (2, 4). Each (a, b) becomes (-b, a).
    out = rotate_half(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert torch.equal(out, torch.tensor([-3.0, -4.0, 1.0, 2.0]))


def test_position_zero_is_not_rotated():
    x = torch.randn(1, 2, 1, HEAD_DIM)
    torch.testing.assert_close(rotate(x, torch.tensor([[0]])), x)


def test_by_hand():
    # Only pair 0 (numbers 0 and 32) has anything in it: the point (1, 0).
    # Its speed is 1, so at position 1 it turns 1 radian, to (cos 1, sin 1).
    x = torch.zeros(1, 1, 1, HEAD_DIM)
    x[..., 0] = 1.0
    out = rotate(x, torch.tensor([[1]]))
    assert out[..., 0].item() == pytest.approx(math.cos(1))
    assert out[..., 32].item() == pytest.approx(math.sin(1))
    out[..., [0, 32]] = 0
    assert torch.all(out == 0)  # nothing else changed


def test_rotation_keeps_each_pair_the_same_length():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 50, HEAD_DIM)
    out = rotate(x, torch.arange(50).expand(2, 50))

    def pair_lengths(t):
        return (t[..., :32] ** 2 + t[..., 32:] ** 2).sqrt()

    torch.testing.assert_close(pair_lengths(out), pair_lengths(x))


def test_only_the_distance_between_tokens_matters():
    # Attention scores a query against a key by multiplying them together.
    # With RoPE, that score depends on how far apart they are, not where.
    torch.manual_seed(0)
    q = torch.randn(1, 1, 1, HEAD_DIM)
    k = torch.randn(1, 1, 1, HEAD_DIM)

    def score(q_position, k_position):
        q_rotated = rotate(q, torch.tensor([[q_position]]))
        k_rotated = rotate(k, torch.tensor([[k_position]]))
        return (q_rotated * k_rotated).sum()

    # 3 apart, at the start and later on: same score
    torch.testing.assert_close(score(5, 2), score(205, 202), atol=1e-3, rtol=1e-4)
    # a different distance: different score
    assert abs(score(5, 2) - score(5, 4)) > 1e-2


# --- Positions ---

def test_one_token_alone_matches_the_full_text():
    # Later, my engine makes one token at a time. Rotating the newest token on
    # its own must give the same answer as rotating it inside the whole text.
    torch.manual_seed(0)
    x = torch.randn(1, 2, 10, HEAD_DIM)
    full = rotate(x, torch.arange(10)[None])
    alone = rotate(x[:, :, 7:8], torch.tensor([[7]]))
    torch.testing.assert_close(alone, full[:, :, 7:8])


def test_each_prompt_has_its_own_positions():
    torch.manual_seed(0)
    x = torch.randn(2, 2, 4, HEAD_DIM)
    positions = torch.tensor([[0, 1, 2, 3], [10, 11, 12, 13]])
    both = rotate(x, positions)
    torch.testing.assert_close(both[:1], rotate(x[:1], positions[:1]))
    torch.testing.assert_close(both[1:], rotate(x[1:], positions[1:]))


# --- Compare with Hugging Face ---

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_matches_hugging_face(device, dtype):
    c = load_config()
    hf_config = AutoConfig.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    mine = RotaryEmbedding(c.head_dim, c.rope_theta).to(device)
    theirs = Qwen2RotaryEmbedding(hf_config).to(device)

    torch.manual_seed(0)
    q = torch.randn(2, c.num_heads, 16, c.head_dim, device=device).to(dtype)
    # Small positions, and big ones near Qwen's limit of 32,768.
    positions = torch.stack([torch.arange(16), torch.arange(30_000, 30_016)]).to(device)

    cos, sin = mine(positions, dtype)
    hf_cos, hf_sin = theirs(q, positions)
    torch.testing.assert_close(cos, hf_cos)
    torch.testing.assert_close(sin, hf_sin)

    hf_q, _ = apply_rotary_pos_emb(q, q, hf_cos, hf_sin)
    torch.testing.assert_close(apply_rope(q, cos, sin), hf_q)
