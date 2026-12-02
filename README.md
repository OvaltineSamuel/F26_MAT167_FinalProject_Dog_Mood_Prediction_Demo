# What mood is this dog in?

Live demo for my MAT 167 final project: upload a dog photo and five classifiers vote on its mood
(angry, calm, sleepy, happy), from raw-pixel SVD bases up to CLIP features with least squares solved by QR.

- `app.py`: Flask server (photos are processed in memory, never saved)
- `models.py`: feature extractors (DINOv2, CLIP) and the linear-algebra classifiers
- `demo_models.npz`: SVD bases, centroids and least-squares weights trained on the Kaggle
  [Doggos Emotion Recognition](https://www.kaggle.com/datasets/skaiaa/doggos-emotion-recognition) training split
- `samples/`: photos of Bailey

Run locally:

    pip install -r requirements.txt
    python app.py        # http://127.0.0.1:8167
