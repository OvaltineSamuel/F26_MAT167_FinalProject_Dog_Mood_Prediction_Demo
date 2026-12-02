"""Dog-mood demo: upload a dog photo, five classifiers from my MAT 167 project vote on its mood.

Local:   python app.py                      -> http://127.0.0.1:8167
Render:  gunicorn app:app --workers 1 --threads 2 --timeout 300 --bind 0.0.0.0:$PORT

Uploaded photos are processed in memory and never written to disk.
"""
import argparse, glob, io, os, threading, time
from flask import Flask, jsonify, request, send_file, abort
from PIL import Image, ImageOps, UnidentifiedImageError
from models import MoodPredictor, CLASSES, HERE

SAMPLE_DIR = os.path.join(HERE, "samples")      # Bailey's photos, sorted by file name (0_food, 1_snow, 2_tiles)
MAX_SIDE = 1024                                  # same size the demo models were checked at (smaller flips borderline photos)
# first guess for how long one prediction takes, until the warm-up below has measured it on this machine
DEFAULT_EXPECTED_MS = int(os.environ.get("DEFAULT_EXPECTED_MS", "15000"))

app = Flask(__name__, static_folder=os.path.join(HERE, "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

# === per-process state ===
# gunicorn imports this file in its parent process and then forks the worker that serves requests.
# A fork copies locks in whatever state they are in, but not the threads holding them, so anything
# loaded or locked before the fork can be stuck forever in the worker. So the models, the lock and the
# warm-up are created lazily, inside the process that actually serves requests (keyed by its pid).
_PROC = {"pid": None}
_BOOT = threading.Lock()                          # only ever held inside a worker, never across a fork


def proc():
    if _PROC["pid"] != os.getpid():
        with _BOOT:
            if _PROC["pid"] != os.getpid():
                _PROC.clear()
                _PROC.update(pid=os.getpid(), predictor=None, ready=threading.Event(),
                             lock=threading.Lock(),           # one prediction at a time keeps memory flat
                             stats={"avg_ms": None, "n": 0, "warm": False})
                threading.Thread(target=_load_and_warm, daemon=True).start()
    return _PROC


def _load_and_warm():
    P = _PROC
    t0 = time.time()
    print(f"[pid {os.getpid()}] loading models...", flush=True)
    P["predictor"] = MoodPredictor()
    P["ready"].set()
    print(f"[pid {os.getpid()}] models loaded in {time.time() - t0:.1f}s", flush=True)
    try:   # one practice prediction so the first visitor doesn't pay the warm-up cost
        if SAMPLES:
            _, ms = timed_predict(Image.open(io.BytesIO(SAMPLES[0])))
            print(f"[pid {os.getpid()}] warm-up prediction: {ms / 1000:.1f}s", flush=True)
    except Exception as e:
        print(f"[pid {os.getpid()}] warm-up failed: {e!r}", flush=True)
    finally:
        P["stats"]["warm"] = True


@app.before_request
def _start_worker():
    proc()          # the first request (Render's health check) starts loading in this worker


SAMPLES = []
for f in sorted(glob.glob(os.path.join(SAMPLE_DIR, "*.jpg"))):
    im = ImageOps.exif_transpose(Image.open(f)).convert("RGB"); im.thumbnail((MAX_SIDE, MAX_SIDE))
    b = io.BytesIO(); im.save(b, "JPEG", quality=88); SAMPLES.append(b.getvalue())
print(f"{len(SAMPLES)} Bailey samples loaded", flush=True)


class NotReady(Exception):
    pass


def timed_predict(im):
    P = proc()
    if not P["ready"].wait(timeout=120):
        raise NotReady("The models are still loading on the server. Try again in a minute.")
    if not P["lock"].acquire(timeout=240):
        raise NotReady("The server is busy with other photos. Try again in a minute.")
    try:
        t = time.time(); res = P["predictor"].predict(im); ms = (time.time() - t) * 1000
        st = P["stats"]  # running average of the last few predictions = the progress ring's "expected" time
        st["avg_ms"] = ms if st["avg_ms"] is None else 0.7 * st["avg_ms"] + 0.3 * ms
        st["n"] += 1
    finally:
        P["lock"].release()
    return res, ms


def expected_ms():
    return int(proc()["stats"]["avg_ms"] or DEFAULT_EXPECTED_MS)


def open_upload(data):
    im = Image.open(io.BytesIO(data))
    if im.format == "JPEG":
        im.draft("RGB", (MAX_SIDE, MAX_SIDE))    # decode big phone JPEGs at reduced size: much faster on a slow CPU
    im.load()
    return im


@app.get("/")
def index():
    return send_file(os.path.join(HERE, "static", "index.html"))


@app.get("/healthz")
def healthz():
    return "ok"


@app.get("/api/samples")
def samples():
    return jsonify({"count": len(SAMPLES), "classes": CLASSES})


@app.get("/api/status")
def status():
    P = proc()
    return jsonify({"warm": P["stats"]["warm"], "expected_ms": expected_ms(), "busy": P["lock"].locked()})


@app.get("/samples/<int:i>.jpg")
def sample(i):
    if not 0 <= i < len(SAMPLES):
        abort(404)
    return send_file(io.BytesIO(SAMPLES[i]), mimetype="image/jpeg")


def run(im):
    im = ImageOps.exif_transpose(im).convert("RGB"); im.thumbnail((MAX_SIDE, MAX_SIDE))
    try:
        res, ms = timed_predict(im)
    except NotReady as e:
        return jsonify({"error": str(e)}), 503
    return jsonify({"models": res, "classes": CLASSES, "ms": int(ms), "expected_ms": expected_ms()})


@app.post("/api/predict")
def predict():
    f = request.files.get("photo")
    if f is None:
        return jsonify({"error": "Choose a photo to upload."}), 400
    try:
        im = open_upload(f.read())
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "That file isn't an image this demo can read. Try a JPG or PNG."}), 400
    return run(im)


@app.post("/api/predict-sample/<int:i>")
def predict_sample(i):
    if not 0 <= i < len(SAMPLES):
        abort(404)
    return run(Image.open(io.BytesIO(SAMPLES[i])))


@app.errorhandler(413)
def too_big(_):
    return jsonify({"error": "That photo is over 20 MB. Try a smaller one."}), 413


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", action="store_true", help="listen on 0.0.0.0 instead of localhost")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8167)))
    a = ap.parse_args()
    proc()          # start loading right away when run directly
    app.run(host="0.0.0.0" if a.public else "127.0.0.1", port=a.port, debug=False, threaded=True)
