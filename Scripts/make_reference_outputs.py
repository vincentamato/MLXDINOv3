# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#     "pillow==12.0.0",
#     "safetensors",
#     "torch",
#     "torchvision",
#     "transformers==4.56.2",
# ]
# ///
"""Regenerates the PyTorch reference outputs that the "Pretrained ViT-S/16" tests compare with.

They are published at
https://huggingface.co/vincentamato/dinov3-vits16-pretrain-lvd1689m-pt-outputs and the tests pin
a revision of that repository, so a new upload changes nothing until the pin is updated.

The checkpoint is gated: accept its license on Hugging Face and set HF_TOKEN.

Usage: uv run Scripts/make_reference_outputs.py <output dir>
"""

import sys
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoImageProcessor, AutoModel

MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"
IMAGE = Path(__file__).resolve().parent.parent / "Tests/MLXDINOv3Tests/Resources/Image.jpg"
LAYER = 6

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

processor = AutoImageProcessor.from_pretrained(MODEL)
# Eager attention, so that the attention weights are returned.
model = AutoModel.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager").eval()

inputs = processor(images=Image.open(IMAGE).convert("RGB"), return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs, output_hidden_states=True, output_attentions=True)

tensors = {
    "last_hidden_state": outputs.last_hidden_state,
    "pooler_output": outputs.pooler_output,
    f"hidden_state_{LAYER}": outputs.hidden_states[LAYER],
    f"attention_{LAYER}": outputs.attentions[LAYER],
}
for name, tensor in tensors.items():
    save_file({name: tensor.contiguous()}, str(out / f"{name}.safetensors"))
    print(f"{name}: {tuple(tensor.shape)}")
