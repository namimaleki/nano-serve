# config.py
#
# The model's settings: how many layers it has, how wide they are, and so on.
# I read them from config.json, which comes with the model.

import json
from dataclasses import dataclass

from huggingface_hub import hf_hub_download

MODEL = "Qwen/Qwen2.5-0.5B"
# The exact version I downloaded, so the files never change.
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"


def model_file(name):
    """Path to one of the model files on my disk. Never downloads anything."""
    return hf_hub_download(MODEL, name, revision=REVISION, local_files_only=True)


@dataclass(frozen=True)
class ModelConfig:
    num_layers: int
    hidden_size: int    # how many numbers describe each token
    num_heads: int      # query heads
    num_kv_heads: int   # key and value heads (fewer, to save memory)
    mlp_size: int       # how wide the MLP gets in the middle
    vocab_size: int     # how many different tokens it can score
    norm_eps: float     # tiny number that stops RMSNorm dividing by 0
    rope_theta: float   # sets how fast RoPE's rotations slow down

    @property
    def head_dim(self):
        """How many numbers each attention head works with."""
        return self.hidden_size // self.num_heads


def load_config():
    with open(model_file("config.json")) as f:
        raw = json.load(f)

    return ModelConfig(
        num_layers=raw["num_hidden_layers"],
        hidden_size=raw["hidden_size"],
        num_heads=raw["num_attention_heads"],
        num_kv_heads=raw["num_key_value_heads"],
        mlp_size=raw["intermediate_size"],
        vocab_size=raw["vocab_size"],
        norm_eps=raw["rms_norm_eps"],
        rope_theta=raw["rope_theta"],
    )
