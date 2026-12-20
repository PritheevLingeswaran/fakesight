# FakeSight

FakeSight detects deepfakes in **videos and photos** (JPG, PNG, WebP) and shows *where* the face looks manipulated with a Grad-CAM heatmap. It runs on CPU; no GPU needed.

## Run (Windows, PowerShell)

```powershell
# Backend: http://localhost:8000 (API docs at /docs)
uv sync --extra dev --extra api
uv run python src/launch.py

# Frontend: http://localhost:3000 (in a second terminal)
cd frontend
npm install
npm run dev
```

## API

```powershell
curl.exe -X POST http://localhost:8000/api/v1/predict-image -F "image=@photo.jpg"
curl.exe -X POST http://localhost:8000/api/v1/analyze -F "video=@video.mp4"
```

## Two checks per face (photos)

1. **Face swap**: the original model, trained on FaceForensics++ deepfake videos.
2. **AI-generated**: a CLIP ViT-L/14 model trained on real faces and on faces made by FLUX and Stable Diffusion (1.5, SDXL), and tested on generators it never saw (DALL-E 3, StyleGAN, a latent diffusion model, Gemini). It is in `models/ai_face_detector/head.pt` (CLIP itself, ~1.7 GB, downloads on the first photo). Retrain it on a free Colab GPU with `notebooks/train_ai_face_detector.ipynb`; accuracy per source is in `models/ai_face_detector/metrics.json`.

A face is marked fake if either check says so. Neither check is perfect: new image generators keep appearing, so treat the result as evidence, not proof.

Tests: `uv run pytest tests/ -q`


