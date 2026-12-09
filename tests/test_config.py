"""Checks the model settings against the real weights.

Run: pytest tests/test_config.py
"""

from safetensors import safe_open

from nanoserve.model.config import load_config, model_file


def test_config_matches_my_plan():
    c = load_config()
    assert c.num_layers == 24
    assert c.hidden_size == 896
    assert c.num_heads == 14
    assert c.num_kv_heads == 2
    assert c.head_dim == 64
    assert c.mlp_size == 4864
    assert c.vocab_size == 151_936
    assert c.norm_eps == 1e-6
    assert c.rope_theta == 1_000_000


def test_config_matches_the_weights():
    # The settings must agree with the shapes of the actual weights.
    c = load_config()
    with safe_open(model_file("model.safetensors"), "pt") as f:
        def shape(name):
            return f.get_slice(name).get_shape()

        layer = "model.layers.0."
        kv_size = c.num_kv_heads * c.head_dim
        assert shape("model.embed_tokens.weight") == [c.vocab_size, c.hidden_size]
        assert shape(layer + "self_attn.k_proj.weight") == [kv_size, c.hidden_size]
        assert shape(layer + "mlp.up_proj.weight") == [c.mlp_size, c.hidden_size]

        # The weight file should have exactly num_layers layers: 0 to 23.
        layers = {k.split(".")[2] for k in f.keys() if ".layers." in k}
        assert len(layers) == c.num_layers
