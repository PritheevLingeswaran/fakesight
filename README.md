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

Tests: `uv run pytest tests/ -q`

## License

Apache-2.0 (see [LICENSE](LICENSE)). Based on the VeridisQuo deepfake detector.
