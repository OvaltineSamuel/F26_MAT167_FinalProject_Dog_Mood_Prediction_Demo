# What mood is this dog in?

Live demo for my MAT 167 final project: upload a dog photo and five classifiers vote on its mood
(angry, calm, sleepy, happy), from raw-pixel SVD bases up to CLIP features with least squares solved by QR.

- `app.py`: Flask server (photos are processed in memory, never saved)
- `models.py`: preprocessing and the linear-algebra classifiers (NumPy only)
- `onnx/`: the two image encoders (DINOv2-base, CLIP ViT-B/16) with 8-bit weights, so the server
  needs no PyTorch and fits in 512 MB of RAM
- `demo_models.npz`: SVD bases, centroids and least-squares weights trained on the Kaggle
  [Doggos Emotion Recognition](https://www.kaggle.com/datasets/skaiaa/doggos-emotion-recognition) training split
- `samples/`: photos of Bailey
- `tools/`: one-time scripts (need `tools/requirements-tools.txt`): `export_onnx.py` rebuilds `onnx/`,
  `evaluate.py` checks test-set accuracy of the deployed models

Test-set accuracy of the deployed 8-bit models (399 photos): pixels 31.6%, DINOv2 + SVD 69.4%,
DINOv2 + least squares 86.0%, CLIP zero-shot 81.2%, CLIP + least squares 96.5%.

Run locally:

    pip install -r requirements.txt
    python app.py        # http://127.0.0.1:8167
