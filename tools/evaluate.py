"""Test-set accuracy of the deployed (8-bit ONNX) demo models, to check that shrinking them cost nothing.

Usage:  python tools/evaluate.py path/to/split_data
"""
import glob, hashlib, os, sys, time
import numpy as np
from PIL import Image, ImageFile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ORT_THREADS", str(os.cpu_count() or 1))
from models import MoodPredictor, CLASSES

ImageFile.LOAD_TRUNCATED_IMAGES = True
FOLDERS = {"angrydogs": "angry", "gooddogs": "calm", "sleepydogs": "sleepy", "smileydogs": "happy"}


def main():
    root = sys.argv[1]
    seen, paths, ys = set(), [], []
    for split in ["train", "validation", "test"]:              # dedup in the same order as the notebook
        for folder, cls in FOLDERS.items():
            for f in sorted(glob.glob(os.path.join(root, split, folder, "*"))):
                h = hashlib.md5(open(f, "rb").read()).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                if split == "test":
                    paths.append(f); ys.append(CLASSES.index(cls))
    y = np.array(ys); P = MoodPredictor(); preds = {}
    t = time.time()
    for f in paths:
        for r in P.predict(Image.open(f)):
            preds.setdefault(r["key"], []).append(CLASSES.index(r["pred"]))
    print(f"{len(paths)} test photos in {time.time() - t:.0f}s")
    for k, v in preds.items():
        print(f"  {k:10s} test acc = {(np.array(v) == y).mean():.3f}")


if __name__ == "__main__":
    main()
