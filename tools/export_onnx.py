"""One-time, run on your own computer (needs torch + transformers + onnx + onnxruntime, NOT needed on Render).

Exports the two image encoders the demo uses to ONNX and stores their weights as 8-bit integers (activations stay float32),
so the web server fits in Render's free 512 MB instance and needs no PyTorch:
    onnx/dino_int8.onnx   DINOv2-base pooled feature (768-d)
    onnx/clip_int8.onnx   CLIP ViT-B/16 image embedding (512-d, after the projection)

Usage:  python tools/export_onnx.py
"""
import os, sys, tempfile
import torch
from torch import nn
from transformers import AutoModel, CLIPModel
import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "onnx")


class Dino(nn.Module):
    def __init__(self):
        super().__init__(); self.m = AutoModel.from_pretrained("facebook/dinov2-base").eval()
    def forward(self, x):
        return self.m(pixel_values=x).pooler_output


class ClipImage(nn.Module):
    def __init__(self):
        super().__init__(); c = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").eval()
        self.vision, self.proj = c.vision_model, c.visual_projection
    def forward(self, x):
        return self.proj(self.vision(pixel_values=x).pooler_output)


def main():
    os.makedirs(OUT, exist_ok=True)
    x = torch.randn(1, 3, 224, 224)
    with tempfile.TemporaryDirectory() as tmp:
        for name, mod in [("dino", Dino()), ("clip", ClipImage())]:
            fp32 = os.path.join(tmp, f"{name}_fp32.onnx")
            with torch.no_grad():
                torch.onnx.export(mod, (x,), fp32, input_names=["pixel_values"], output_names=["embedding"],
                                  opset_version=17, dynamo=False)
            out = os.path.join(OUT, f"{name}_int8.onnx")
            # weight-only 8-bit (block-wise): the stored weights shrink 4x, activations stay float32.
            # (Full dynamic int8 also rounds activations, which wrecks DINOv2's features: cosine 0.1 to fp32.)
            q = MatMulNBitsQuantizer(onnx.load(fp32), bits=8, block_size=128, is_symmetric=True, accuracy_level=4)
            q.process()
            onnx.save_model(q.model.model, out)
            print(f"{name}: {os.path.getsize(out) / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    sys.exit(main())
