# rope.py 
# RoPE incoporates positional embeddings into the attention through rotating the key and query pairs 
# The problem is that attention compares tokens with each other, but on its own it can't tell what order they're in 
# so we need a method to incoporate tokens positions into attention. RoPE does this by rotating each token's numbers
# by an angle that depends on its position. Token 0 isn't rotated, token 1 a little, token 2 a bit more and so on. 

# what goes in: positions (where each token is in the text), Shape: [batch, tokens]
#               x : the queries or keys for each attention head (64 numbers per head), Shape: [batch, heads, tokens, 64]
# what comes out is the same numbers rotates (same shape as x)

# How the rotation works: The 64 numbers are used as 32 pairs: number i goes with number i + 32. Each pair is a point on a flat plane, 
# and it gets turned by angle = position * speed. Note that the original rope paper pairs adjacent neighbors 0 w 1 2 w 3 and so on but qwen pairs this way and the math will be the same. 
# Each pair has its own speed. The first pair turns 1 radian per position, and the last turns about 0.0000015. Like hands on a clock: fast one tell
# nearby tokens apart, slow ones tell far apart tokens apart. 

#  Where it's used: inside attention, on the queries and keys (not the values), in all 24 layers. The angles only depend on the positions, so we work out
# cos and sin once per model run and share them with all 24 layers. 

import torch 
from torch import nn

class RotaryEmbedding(nn.Module): 
    def __init__(self, head_dim, theta): 
        super().__init__()
        # One speed per pair: 1 / theta^(0/64), 1 / theta^(2/64) ..
        # For qwen theta = 1, 000, 000 
        exponents = torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim
        speeds = 1 / (theta ** exponents)

        # a buffer belongs to the model (it moves to the GPU with it), but it isn't learned. 
        self.register_buffer("speeds", speeds, persistent=False) # persistent = False: it's not in the weight file so the loader won't look for it 


    def forward(self, positions, dtype):
        """ Work out cos and sin of every angle. Both have shape [batch, tokens, head_dim]"""

        # [batch, tokens, 1] * [32] -> [batch, tokens, 32]
        angles = positions[..., None].float() * self.speeds

        # Number i and number i + 32 share3 an angle, so we repeat the 32 angles 
        angles = torch.cat((angles, angles), dim=-1) # [batch, tokens, 64]

        return angles.cos().to(dtype), angles.sin().to(dtype)


def rotate_half(x):
    """Turn each par (a, b) into (-b, a). That's the pair turned 90 degrees"""
    first = x[..., : x.shape[-1] // 2]   # numbers 0..31 (the a's)
    second = x[..., x.shape[-1] // 2 :]  # numbers 32..63 (the b's)
    return torch.cat((-second, first), dim=-1)


def apply_rope(x, cos, sin):
    """Rotate x by the angles in cos and sin. x: [batch, heads, tokens, head_dim]"""
    # cos and sin have no heads dimension. Adding one of size 1 makes every
    # head use the same angles. [batch, tokens, 64] -> [batch, 1, tokens, 64]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    # Turning a pair (a, b) by an angle gives:
    #   new a = a * cos - b * sin
    #   new b = b * cos + a * sin
    # rotate_half(x) is (-b, a), so this one line does both, for every pair.
    return (x * cos) + (rotate_half(x) * sin)
