"""Tests for my RMSNorm.

Run: pytest tests/test_rms_norm.py
"""

import pytest
import torch
from safetensors import safe_open
from torch import nn
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

from nanoserve.model.config import load_config, model_file
from nanoserve.model.rms_norm import RMSNorm


# --- the weight ---

def test_weight_starts_as_ones():
    norm = RMSNorm(5, eps=1e-6)
    assert isinstance(norm.weight, nn.Parameter)
    assert torch.equal(norm.weight, torch.ones(5))


# --- forward ---

def test_by_hand():
    # mean of squares = (9 + 16) / 2 = 12.5, and sqrt(12.5) = 3.5355
    # so [3, 4] becomes [3 / 3.5355, 4 / 3.5355]
    out = RMSNorm(2, eps=0)(torch.tensor([[[3.0, 4.0]]]))
    torch.testing.assert_close(out, torch.tensor([[[0.8485281, 1.1313708]]]))


def test_each_token_is_separate():
    # The second token is 100 times bigger, but both should come out the same.
    out = RMSNorm(2, eps=0)(torch.tensor([[[3.0, 4.0], [300.0, 400.0]]]))
    torch.testing.assert_close(out[0, 0], out[0, 1])


def test_weight_is_used():
    norm = RMSNorm(2, eps=0)
    norm.weight.data = torch.tensor([2.0, 10.0])
    out = norm(torch.tensor([[[3.0, 4.0]]]))
    torch.testing.assert_close(out, torch.tensor([[[1.6970563, 11.313708]]]))


def test_zeros_stay_zeros():
    # Without eps this would be 0 / 0, which gives nan ("not a number").
    out = RMSNorm(4, eps=1e-6)(torch.zeros(1, 1, 4))
    assert torch.equal(out, torch.zeros(1, 1, 4))


def test_float16_does_not_overflow():
    # float16 only goes up to 65504, and 300 * 300 = 90000 is too big for it.
    norm = RMSNorm(4, eps=1e-6).half()
    out = norm(torch.full((1, 1, 4), 300.0, dtype=torch.float16))
    torch.testing.assert_close(out, torch.ones(1, 1, 4, dtype=torch.float16))


# --- Compare with Hugging Face ---

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_matches_hugging_face(dtype, scale):
    # Real weights from the first layer. Tiny inputs (1e-3) check that eps is
    # inside the square root.
    c = load_config()
    with safe_open(model_file("model.safetensors"), "pt") as f:
        weight = f.get_tensor("model.layers.0.input_layernorm.weight").to(dtype)

    mine = RMSNorm(c.hidden_size, c.norm_eps)
    theirs = Qwen2RMSNorm(c.hidden_size, c.norm_eps)
    mine.weight.data = weight
    theirs.weight.data = weight

    torch.manual_seed(0)
    x = (torch.randn(2, 10, c.hidden_size) * scale).to(dtype)
    out = mine(x)
    assert out.dtype == dtype
    assert out.shape == x.shape
    torch.testing.assert_close(out, theirs(x))
