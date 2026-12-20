"""
Tests for POST /api/v1/predict-image.

These run the real model and face detector on CPU (loaded once for the whole
module). Face images are frames taken at test time from the sample videos in
data/, so no image files are stored in the repo.
"""

import os
import sys
import base64
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from fastapi.testclient import TestClient

from api.app import create_app
from api.config import APISettings

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "FaceForensics++_C23_test"
REAL_VIDEO = DATA_DIR / "original" / "000.mp4"
FAKE_VIDEO = DATA_DIR / "FaceShifter" / "008_990.mp4"
GROUP_VIDEO = DATA_DIR / "DeepFakeDetection" / "01_02__meeting_serious__YVGY8LOK.mp4"
URL = "/api/v1/predict-image"


def first_frame(video: Path) -> np.ndarray:
    """Read frame 0 of a video as a BGR image."""
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    assert ok, f"Could not read {video}"
    return frame


def encode(image: np.ndarray, ext: str) -> bytes:
    """Encode a BGR image to file bytes (".jpg", ".png" or ".webp")."""
    ok, buf = cv2.imencode(ext, image)
    assert ok
    return buf.tobytes()


def post_image(client: TestClient, name: str, content: bytes, mime: str = "image/jpeg"):
    return client.post(URL, files={"image": (name, content, mime)})


def assert_png_base64(value: str) -> None:
    """The value must decode to a non-empty PNG image."""
    png = base64.b64decode(value)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    decoded = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.size > 0


@pytest.fixture(scope="module")
def client():
    """App with the real model, started once for this module."""
    app = create_app(APISettings())
    with TestClient(app) as test_client:
        yield test_client


class TestPredictImageFaces:
    """Photos with faces."""

    def test_real_face(self, client):
        """Frame 0 of an original (unmanipulated) video is classified real."""
        response = post_image(client, "real.jpg", encode(first_frame(REAL_VIDEO), ".jpg"))

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["num_faces"] == 1
        face = body["faces"][0]
        assert face["label"] == "real"
        assert 0.5 < face["confidence"] <= 1.0
        assert set(face["bbox"]) == {"x", "y", "width", "height"}
        assert face["bbox"]["width"] > 0 and face["bbox"]["height"] > 0
        assert_png_base64(face["heatmap_png_base64"])
        assert_png_base64(body["overlay_png_base64"])
        assert (body["image_width"], body["image_height"]) == (640, 480)

    def test_fake_face(self, client):
        """Frame 0 of a FaceShifter deepfake is classified fake (sent as WebP)."""
        response = post_image(client, "fake.webp", encode(first_frame(FAKE_VIDEO), ".webp"), "image/webp")

        assert response.status_code == 200, response.text
        face = response.json()["faces"][0]
        assert face["label"] == "fake"
        assert 0.5 < face["confidence"] <= 1.0
        assert_png_base64(face["heatmap_png_base64"])

    def test_multiple_faces_one_result_each(self, client):
        """A frame with several people returns one result per face (sent as PNG)."""
        response = post_image(client, "group.png", encode(first_frame(GROUP_VIDEO), ".png"), "image/png")

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["num_faces"] >= 2
        assert len(body["faces"]) == body["num_faces"] == body["total_faces_detected"]
        boxes = {(f["bbox"]["x"], f["bbox"]["y"]) for f in body["faces"]}
        assert len(boxes) == body["num_faces"]  # different faces, not the same one repeated
        for face in body["faces"]:
            assert face["label"] in {"real", "fake"}
            assert_png_base64(face["heatmap_png_base64"])


class TestAIGeneratedVerdict:
    """The AI-generated face detector can turn a face-swap "real" into an overall "fake"."""

    class StubDetector:
        threshold = 0.5

        def __init__(self, prob):
            self.prob = prob

        def predict(self, image, bboxes):
            return np.full(len(bboxes), self.prob, dtype=np.float32)

    @pytest.fixture
    def with_ai_prob(self, client):
        service = client.app.state.inference_service
        saved = service._ai_detector, service._ai_detector_tried

        def use(prob):
            service._ai_detector, service._ai_detector_tried = self.StubDetector(prob), True
        yield use
        service._ai_detector, service._ai_detector_tried = saved

    def test_ai_generated_face_is_fake(self, client, with_ai_prob):
        with_ai_prob(0.93)
        face = post_image(client, "real.jpg", encode(first_frame(REAL_VIDEO), ".jpg")).json()["faces"][0]
        assert face["face_swap_label"] == "real"
        assert face["ai_generated"] is True
        assert (face["label"], face["confidence"]) == ("fake", pytest.approx(0.93))

    def test_real_needs_both_models_to_agree(self, client, with_ai_prob):
        with_ai_prob(0.2)
        face = post_image(client, "real.jpg", encode(first_frame(REAL_VIDEO), ".jpg")).json()["faces"][0]
        assert face["label"] == "real" and face["ai_generated"] is False
        assert face["ai_generated_probability"] == pytest.approx(0.2)
        assert face["confidence"] <= 0.8 + 1e-6


class TestPredictImageErrors:
    """Inputs that must be rejected with a clear message."""

    def test_no_face(self, client):
        """A plain grey picture has no face."""
        blank = np.full((400, 400, 3), 200, dtype=np.uint8)
        response = post_image(client, "blank.png", encode(blank, ".png"), "image/png")

        assert response.status_code == 422
        assert "No face detected" in response.json()["detail"]

    def test_wrong_file_extension(self, client):
        """A text file is refused by its extension."""
        response = post_image(client, "notes.txt", b"hello", "text/plain")

        assert response.status_code == 422
        assert "Unsupported file format: .txt" in response.json()["detail"]

    def test_wrong_content_with_image_extension(self, client):
        """A file named .jpg that is not really an image is refused."""
        response = post_image(client, "fake_photo.jpg", b"not really a jpeg" * 10)

        assert response.status_code == 422
        assert "Could not read the image" in response.json()["detail"]

    def test_video_sent_as_image_is_refused(self, client):
        """A video is not accepted by the image endpoint."""
        response = post_image(client, "clip.mp4", REAL_VIDEO.read_bytes(), "video/mp4")

        assert response.status_code == 422

    def test_too_many_pixels(self, client):
        """An image above the megapixel limit is refused before analysis."""
        settings = client.app.state.settings
        original = settings.max_image_megapixels
        settings.max_image_megapixels = 0.1  # 640x480 = 0.3 MP is now too large
        try:
            response = post_image(client, "real.jpg", encode(first_frame(REAL_VIDEO), ".jpg"))
        finally:
            settings.max_image_megapixels = original

        assert response.status_code == 413
        assert "Image too large" in response.json()["detail"]

    def test_file_too_big(self, client):
        """A file above the size limit is refused."""
        settings = client.app.state.settings
        too_big = b"\xff\xd8" + b"0" * (settings.max_image_size_mb * 1024 * 1024)
        response = post_image(client, "huge.jpg", too_big)

        assert response.status_code == 413
        assert "File too large" in response.json()["detail"]
