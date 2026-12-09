
# attention.py
#
# Attention lets each token gather information from the other tokens in the
# sequence. For example, "it" can look back at "dog" to help understand what
# it refers to.
#
# Each token gets three representations:
#   Q (query): what information am I looking for?
#   K (key):   what information do I contain?
#   V (value): what information should I pass along?
#
# We compare queries against keys to calculate attention scores. Softmax turns
# those scores into weights, which determine how much information to gather
# from each token's value.
#
# This model uses 14 query heads and 2 key/value heads. Each KV head is shared
# by 7 query heads. This is called Grouped Query Attention (GQA). It reduces
# the amount of K/V data we need to store in the KV cache during inference.
#
# Input / output:
#   x         token representations after RMSNorm: [batch, tokens, 896]
#   cos, sin  RoPE positional information:          [batch, tokens, 64]
#   out       updated token representations:        [batch, tokens, 896]
#
# This module is used once in each Transformer layer:
#   x = x + attention(RMSNorm(x), cos, sin)
#
# I'm implementing attention myself because it's a core part of the
# inference engine. Later, I'll build on this for the KV cache (M3),
# paged KV cache (M6), and custom GPU kernels (M7).

import math

import torch
from torch import nn

from nanoserve.model.rope import apply_rope


class Attention(nn.Module):
    def __init__(self, hidden_size, num_heads, num_kv_heads):
        super().__init__()

        self.num_heads = num_heads                  # 14 query heads
        self.num_kv_heads = num_kv_heads            # 2 key/value heads
        self.head_dim = hidden_size // num_heads    # 896 / 14 = 64 features per head
        kv_size = num_kv_heads * self.head_dim      # 2 * 64 = 128

        # Each projection is a learned linear transformation: y = xW^T + b.
        # The model learns the Q, K and V representations during training.
        #
        # Q produces 14 heads, while K and V only produce 2 heads because
        # multiple query heads will share the same key/value heads.
        # The names match the model's weight file so we can load its weights.
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=True)  # 896 -> 896
        self.k_proj = nn.Linear(hidden_size, kv_size, bias=True)      # 896 -> 128
        self.v_proj = nn.Linear(hidden_size, kv_size, bias=True)      # 896 -> 128
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False) # 896 -> 896

    def forward(self, x, cos, sin):
        batch, tokens, _ = x.shape

        # 1. Project the input into Q, K and V.
        #    Each token starts with 896 features. We split those features into
        #    separate heads so each head can learn different relationships.
        #
        #    view splits the features into heads:
        #      Q: [batch, tokens, 896] -> [batch, tokens, 14, 64]
        #      K/V: [batch, tokens, 896] -> [batch, tokens, 2, 64]
        #
        #    transpose moves the head dimension before the token dimension.
        #    This lets us perform attention separately for each head.
        #      Q: [batch, 14, tokens, 64]
        #      K/V: [batch, 2, tokens, 64]
        q = self.q_proj(x).view(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, tokens, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, tokens, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # 2. Apply RoPE to Q and K to give them positional information.
        #    It rotates pairs of values based on each token's position.
        #    This allows attention scores to reflect the relative positions
        #    of tokens. V doesn't need this because it carries the information
        #    we retrieve, rather than determining which tokens to look at.
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # 3. GQA: each KV head is shared by 7 query heads.
        #    We repeat each KV head 7 times so its dimensions match Q.
        #      Before: [batch, 2, tokens, 64]
        #      After:  [batch, 14, tokens, 64]
        #
        #    The order is K0 repeated 7 times, then K1 repeated 7 times.
        #    This is a straightforward implementation; an optimized version
        #    can share KV heads without physically copying them.
        groups = self.num_heads // self.num_kv_heads  # 14 / 2 = 7
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)

        # 4. Calculate how relevant each key is to each query.
        #    The dot product compares a query against every key.
        #
        #      Q:       [batch, 14, tokens, 64]
        #      K^T:     [batch, 14, 64, tokens]
        #      Scores:  [batch, 14, tokens, tokens]
        #
        #    Each row contains the scores for one query token against all
        #    key tokens. We divide by sqrt(64) = 8 to keep the scores from
        #    getting too large, which helps softmax remain stable.
        scores = (q @ k.transpose(2, 3)) / math.sqrt(self.head_dim)

        # 5. Apply a causal mask so tokens can't look at future tokens.
        #    triu(1) marks positions above the diagonal (future positions).
        #    We replace their scores with -inf, so softmax gives them zero
        #    attention weight.
        #
        #    The [tokens, tokens] mask broadcasts across the batch and heads.
        future = torch.ones(tokens, tokens, dtype=torch.bool, device=x.device).triu(1)
        scores = scores.masked_fill(future, float("-inf"))

        # 6. Convert scores into attention weights using softmax.
        #    Each row now adds up to 1, giving us the proportion of attention
        #    each query token pays to the available key tokens.
        #
        #    Calculate in float32 for better numerical precision, then
        #    convert back to the model's dtype to save memory.
        weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)

        # 7. Use the attention weights to gather information from V.
        #    Each output is a weighted sum of the value vectors.
        #
        #      Weights: [batch, 14, tokens, tokens]
        #      V:       [batch, 14, tokens, 64]
        #      Output:  [batch, 14, tokens, 64]
        #
        #    Q and K decide where to look; V determines what information
        #    we actually retrieve.
        out = weights @ v

        # 8. Combine the 14 heads back into one representation per token.
        #    First move tokens before heads, then join the 14 groups of 64.
        #      [batch, 14, tokens, 64] -> [batch, tokens, 14, 64]
        #      [batch, tokens, 14, 64] -> [batch, tokens, 896]
        out = out.transpose(1, 2).reshape(batch, tokens, -1)

        # 9. Apply the output projection to learn how to combine information
        #    from the different heads. The output shape stays [batch, tokens, 896].
        return self.o_proj(out)
