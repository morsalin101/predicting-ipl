# IPL Win Predictor API

FastAPI app for IPL win probability prediction using a pre-trained model bundle.

## Run locally (Docker)

```bash
docker build -t ipl-win-predictor .
docker run --rm -p 7860:7860 ipl-win-predictor
```

API will be available at:

- `http://localhost:7860/docs`
- `http://localhost:7860/predict_pre_match`
- `http://localhost:7860/predict_live`

## Deploy to Hugging Face Spaces (Docker)

1. Create a new Space and choose **Docker** SDK.
2. Push this repository files to the Space repository.
3. Hugging Face automatically builds from `Dockerfile` and runs the container.

The container serves on port `7860`, which is the expected Spaces default.