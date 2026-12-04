"""Tests for my Phase 0 CUDA extension (nanoserve._core.add).

I compare against PyTorch's own a + b, which I trust. It's the same
build -> verify -> measure idea as the rest of the project, just tiny.
The sizes and bad inputs are picked to hit the spots where bugs usually hide.

Run: pytest -v
"""

import pytest
import torch

from nanoserve import _core

# Skip instead of fail on a machine without a GPU.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA GPU"
)


# 0 = empty (early return), 1 = one busy thread,
# 255/256/257 = around one block, 1_000_003 = big with a partial last block.
@pytest.mark.parametrize("n", [0, 1, 255, 256, 257, 1_000_003])
def test_add_matches_torch(n):
    torch.manual_seed(0)  # same numbers every run
    a = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    torch.testing.assert_close(_core.add(a, b), a + b)


def test_add_2d():
    # The kernel just sees 37 * 129 floats in a row. Shape should come back.
    a = torch.randn(37, 129, device="cuda")
    b = torch.randn(37, 129, device="cuda")
    torch.testing.assert_close(_core.add(a, b), a + b)


def test_add_non_contiguous():
    # .t() flips the shape but leaves memory in the old order. Only a is flipped:
    # if both were, their orders would match and hide a missing .contiguous().
    a = torch.randn(64, 33, device="cuda").t()
    b = torch.randn(33, 64, device="cuda")
    assert not a.is_contiguous()
    torch.testing.assert_close(_core.add(a, b), a + b)


# Bad inputs should raise a clear RuntimeError (from TORCH_CHECK).

def test_rejects_cpu_tensors():
    a = torch.randn(10)  # CPU
    with pytest.raises(RuntimeError, match="GPU"):
        _core.add(a, a)


def test_rejects_wrong_dtype():
    a = torch.randn(10, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError, match="float32"):
        _core.add(a, a)


def test_rejects_shape_mismatch():
    a = torch.randn(10, device="cuda")
    b = torch.randn(11, device="cuda")
    with pytest.raises(RuntimeError, match="same shape"):
        _core.add(a, b)
