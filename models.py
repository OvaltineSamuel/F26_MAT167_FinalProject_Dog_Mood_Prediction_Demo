"""Shared model code for the dog-mood demo (same methods as MAT167_Final_Project.ipynb)."""
import os
import numpy as np
import torch
import torchvision.transforms as Tv
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["angry", "calm", "sleepy", "happy"]
FOLDER_TO_CLASS = {"angrydogs": "angry", "gooddogs": "calm", "sleepydogs": "sleepy", "smileydogs": "happy"}
PROMPTS = {
    "angry":  ["a photo of an angry dog", "a photo of an aggressive dog showing its teeth", "a growling dog"],
    "calm":   ["a photo of a calm dog", "a photo of a relaxed, attentive dog", "a photo of a good, well-behaved dog"],
    "sleepy": ["a photo of a sleepy dog", "a photo of a dog sleeping", "a tired dog lying down"],
    "happy":  ["a photo of a happy dog", "a photo of a smiling dog", "a joyful dog with its mouth open"],
}
DINO_NAME, CLIP_NAME = "facebook/dinov2-base", "openai/clip-vit-base-patch16"
IMG_PX = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIPN = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
dino_tf = Tv.Compose([Tv.Resize(256, interpolation=Tv.InterpolationMode.BICUBIC), Tv.CenterCrop(224),
                      Tv.ToTensor(), Tv.Normalize(*IMNET)])
clip_tf = Tv.Compose([Tv.Resize(224, interpolation=Tv.InterpolationMode.BICUBIC), Tv.CenterCrop(224),
                      Tv.ToTensor(), Tv.Normalize(*CLIPN)])


def l2n(X):
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def load_backbones():
    from transformers import AutoModel, CLIPModel, CLIPTokenizer
    dino = AutoModel.from_pretrained(DINO_NAME).to(DEVICE).eval()
    clip = CLIPModel.from_pretrained(CLIP_NAME).to(DEVICE).eval()
    tok = CLIPTokenizer.from_pretrained(CLIP_NAME)
    return {"dino": dino, "clip": clip, "tok": tok}


@torch.no_grad()
def embed_images(bb, imgs, n=None, batch=16, verbose=False):
    fd, fc, buf = [], [], []

    def flush():
        xd = torch.stack([dino_tf(i) for i in buf]).to(DEVICE)
        xc = torch.stack([clip_tf(i) for i in buf]).to(DEVICE)
        fd.append(bb["dino"](pixel_values=xd).pooler_output.float().cpu())
        fc.append(bb["clip"].visual_projection(bb["clip"].vision_model(pixel_values=xc).pooler_output).float().cpu())
        buf.clear()

    for k, im in enumerate(imgs):
        buf.append(im)
        if len(buf) == batch:
            flush()
            if verbose and (k + 1) % (batch * 10) == 0:
                print(f"  embedded {k + 1}/{n}")
    if buf:
        flush()
    return torch.cat(fd).numpy(), torch.cat(fc).numpy()


@torch.no_grad()
def embed_text(bb, prompts):
    flat = [p for c in CLASSES for p in prompts[c]]
    t = bb["tok"](flat, padding=True, return_tensors="pt").to(DEVICE)
    T = bb["clip"].text_projection(bb["clip"].text_model(**t).pooler_output).float().cpu().numpy()
    T = l2n(T).reshape(len(CLASSES), -1, T.shape[1]).mean(1)       # one averaged text vector per mood
    return l2n(T)


def pixel_vector(im):
    im = im.convert("L"); w, h = im.size; s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((IMG_PX, IMG_PX), Image.BILINEAR)
    return np.asarray(im, dtype=np.float64).ravel() / 255.0


def ridge_lstsq_qr(X, Y, lam):
    """min ||XW - Y||_F^2 + lam ||W||_F^2  via QR of the stacked matrix [X; sqrt(lam) I]."""
    n = X.shape[1]
    Q, R = np.linalg.qr(np.vstack([X, np.sqrt(lam) * np.eye(n)]))
    return np.linalg.solve(R, Q.T @ np.vstack([Y, np.zeros((n, Y.shape[1]))]))


def svd_bases(F, y, k):
    """Elden ch. 10: an orthonormal basis (first k left singular vectors) per class."""
    return np.stack([np.linalg.svd(F[y == c].T, full_matrices=False)[0][:, :k] for c in range(len(CLASSES))])


def softmax(z, t=1.0):
    z = np.asarray(z, dtype=np.float64) / t
    e = np.exp(z - z.max()); return e / e.sum()


def subspace_scores(B, x):
    """relative residual ||(I - U U^T) x|| / ||x|| for each class basis; smaller = better."""
    return np.array([np.linalg.norm(x - U @ (U.T @ x)) / np.linalg.norm(x) for U in B])


class MoodPredictor:
    def __init__(self, path=os.path.join(HERE, "demo_models.npz")):
        self.m = dict(np.load(path))
        self.bb = load_backbones()

    def predict(self, im):
        im = ImageOps.exif_transpose(im).convert("RGB")
        fd, fc = embed_images(self.bb, [im])
        fd, fc = fd[0].astype(np.float64), fc[0].astype(np.float64)
        m, out = self.m, []

        def add(key, name, how, scores):
            p = scores / scores.sum()
            out.append({"key": key, "name": name, "how": how, "probs": p.round(4).tolist(),
                        "pred": CLASSES[int(np.argmax(p))]})

        r = subspace_scores(m["pix_bases"], pixel_vector(im))
        add("pixels", "Raw pixels + SVD bases", "64×64 grayscale vector, smallest residual to each mood's SVD subspace",
            softmax(-r, 0.01))
        cos = l2n(fc) @ m["text_emb"].T
        add("clip_zero", "CLIP zero-shot", "cosine similarity between the photo and the words for each mood",
            softmax(cos, 0.01))
        r = subspace_scores(m["dino_bases"], fd)
        add("dino_svd", "DINOv2 + SVD bases", "same SVD-basis classifier, on DINOv2 features",
            softmax(-r, 0.01))
        x = np.r_[(fd - m["dino_mu"]) / m["dino_sd"], 1.0]
        add("dino_ls", "DINOv2 + least squares", "ridge least squares solved with QR", softmax(x @ m["dino_W"], 0.1))
        x = np.r_[(fc - m["clip_mu"]) / m["clip_sd"], 1.0]
        add("clip_ls", "CLIP + least squares", "ridge least squares solved with QR (best on the test set)",
            softmax(x @ m["clip_W"], 0.1))
        return out
