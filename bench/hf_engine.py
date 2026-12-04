# hf_engine.py
#
# Wraps Hugging Face's generate() so my harness can time it. This is the
# baseline: the speed my own engine has to beat.
#
# The harness wants a function: engine(request, on_token). load_hf_engine()
# loads the model and gives back that function.

import torch
from transformers import AutoModelForCausalLM
from transformers.generation.streamers import BaseStreamer

MODEL = "Qwen/Qwen2.5-0.5B"

# The exact version of the model files I downloaded, so it never changes.
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"


class TokenStreamer(BaseStreamer):
    """Hugging Face calls put() each time a token is ready."""

    def __init__(self, on_token):
        self.on_token = on_token
        self.seen_prompt = False

    def put(self, value):
        # The first call is the prompt, not a new token, so I skip it.
        if not self.seen_prompt:
            self.seen_prompt = True
            return
        self.on_token()

    def end(self):
        pass  # nothing to clean up


def load_hf_engine():
    # BF16 = 2 bytes per number instead of 4. Half the memory of FP32.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    model.eval()  # I'm using the model, not training it

    # No "end of text" token, so it always makes as many tokens as I ask for.
    model.generation_config.eos_token_id = None
    model.generation_config.pad_token_id = 151_643

    @torch.inference_mode()  # skips bookkeeping that only training needs
    def engine(request, on_token):
        # [prompt_ids] makes it a batch with 1 prompt in it.
        input_ids = torch.tensor([request.prompt_ids], device="cuda")
        model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),  # every token is real
            max_new_tokens=request.max_new_tokens,
            do_sample=False,  # greedy: always take the most likely token
            streamer=TokenStreamer(on_token),
        )

    return engine
