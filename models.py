"""Model code for the dog-mood demo (same methods as MAT167_Final_Project.ipynb), without PyTorch.

The two image encoders (DINOv2-base, CLIP ViT-B/16) run as 8-bit ONNX models (see tools/export_onnx.py),
so the server fits in a 512 MB instance. Everything after the encoders is plain NumPy linear algebra.
"""
import os
import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["angry", "calm", "sleepy", "happy"]
IMG_PX = 64
IMNET = (np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225]))
CLIPN = (np.array([0.48145466, 0.4578275, 0.40821073]), np.array([0.26862954, 0.26130258, 0.27577711]))


def l2n(X):
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


# === preprocessing (matches torchvision Resize(short side, BICUBIC) + CenterCrop(224) + Normalize) ===
def to_input(im, short, mean_std, crop=224):
    w, h = im.size
    if w <= h:
        nw, nh = short, int(short * h / w)
    else:
        nw, nh = int(short * w / h), short
    im = im.resize((nw, nh), Image.BICUBIC)
    top, left = int(round((nh - crop) / 2.0)), int(round((nw - crop) / 2.0))
    im = im.crop((left, top, left + crop, top + crop))
    x = np.asarray(im, dtype=np.float32) / 255.0
    x = (x - mean_std[0]) / mean_std[1]
    return x.transpose(2, 0, 1)[None].astype(np.float32)          # 1 x 3 x 224 x 224


def pixel_vector(im):
    im = im.convert("L"); w, h = im.size; s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((IMG_PX, IMG_PX), Image.BILINEAR)
    return np.asarray(im, dtype=np.float64).ravel() / 255.0


# === the linear algebra (training happens in the notebook / train_demo_models.py) ===
def ridge_lstsq_qr(X, Y, lam):
    """min ||XW - Y||_F^2 + lam ||W||_F^2  via QR of the stacked matrix [X; sqrt(lam) I]."""
    n = X.shape[1]
    Q, R = np.linalg.qr(np.vstack([X, np.sqrt(lam) * np.eye(n)]))
    return np.linalg.solve(R, Q.T @ np.vstack([Y, np.zeros((n, Y.shape[1]))]))


def softmax(z, t=1.0):
    z = np.asarray(z, dtype=np.float64) / t
    e = np.exp(z - z.max()); return e / e.sum()


def subspace_scores(B, x):
    """relative residual ||(I - U U^T) x|| / ||x|| for each class basis; smaller = better."""
    return np.array([np.linalg.norm(x - U @ (U.T @ x)) / np.linalg.norm(x) for U in B])


def load_session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "1"))   # Render free = 0.1 CPU: more threads only thrash
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False                                     # keeps resident memory low between requests
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


class MoodPredictor:
    def __init__(self, path=os.path.join(HERE, "demo_models.npz")):
        m = dict(np.load(path))
        keep = ["pix_bases", "text_emb", "dino_bases", "dino_mu", "dino_sd", "dino_W", "clip_mu", "clip_sd", "clip_W"]
        self.m = {k: m[k] for k in keep}
        self.dino = load_session(os.path.join(HERE, "onnx", "dino_int8.onnx"))
        self.clip = load_session(os.path.join(HERE, "onnx", "clip_int8.onnx"))

    def features(self, im):
        im = ImageOps.exif_transpose(im).convert("RGB")
        fd = self.dino.run(None, {"pixel_values": to_input(im, 256, IMNET)})[0][0]
        fc = self.clip.run(None, {"pixel_values": to_input(im, 224, CLIPN)})[0][0]
        return im, fd.astype(np.float64), fc.astype(np.float64)

    def predict(self, im):
        im, fd, fc = self.features(im)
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
