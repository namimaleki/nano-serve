# rms_norm.py
#
# RMSNorm scales each token's numbers back to a normal size, so they don't get
# too big or too small as they pass through the model.
#
#   out = weight * x / sqrt(mean(x^2) + eps)
#
# What goes in and out:
#   x    the tokens partway through the model. Each token is a list of 896
#        numbers that hold what the model knows about it so far.
#        Shape: [batch, tokens, 896]
#   out  the same tokens, rescaled. Same shape as x.
#
# Where it's used: twice in each of the 24 layers, and once at the very end.
# That's 49 times each time the model runs.
#
#   tokens -> layer 1 -> ... -> layer 24 -> RMSNorm -> scores for next token
#
#   Inside one layer:
#     x = x + attention(RMSNorm(x))
#     x = x + mlp(RMSNorm(x))
#
#   The "x +" keeps the original x, and only the copy going into attention or
#   the MLP is rescaled.
#
# Why I'm writing my own: Qwen's weights were trained with RMSNorm, so I need
# the same math to get the same answers. Later (M7) I'll replace this version
# with one fast GPU kernel, and use this one to check it.

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        # Tiny number that stops me dividing by 0 if a token is all zeros.
        self.eps = eps

        # One learned number per position (896 of them). They start at 1, which
        # changes nothing. Later I load Qwen's real values into them.
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        # Squaring can make numbers too big for float16, so I do the math in
        # float32 and change back at the end.
        original_dtype = x.dtype
        x = x.to(torch.float32)

        # Mean of the squares, one answer per token. -1 = the last dimension.
        # Shape: [batch, tokens, 896] -> [batch, tokens, 1]
        mean_square = x.pow(2).mean(-1, keepdim=True)

        # rsqrt(y) = 1 / sqrt(y), so this divides each token by its size.
        out = x * torch.rsqrt(mean_square + self.eps)

        # Change back, then scale each position by its learned weight.
        return self.weight * out.to(original_dtype)
