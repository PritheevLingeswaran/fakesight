"""Second check for photos: was this face made by a text-to-image model?

The face-swap model (DeepFakeDetector) was trained on FaceForensics++ and does not
see fully generated images (FLUX, SDXL, DALL-E 3, Midjourney, Gemini...). This
detector covers that case: a frozen CLIP ViT-L/14 image encoder, whose features are
known to separate real from generated images across generators, plus a small head
trained by notebooks/train_ai_face_detector.ipynb (scripts/train_ai_face_detector.py).

prepare_face() is used by both training and inference so the two never drift apart.
"""

import logging
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn

CLIP_MODEL_ID = "openai/clip-vit-large-patch14"
FACE_SIZE = 160
"""Every face is shrunk to this before the encoder. The real faces available for
training are small (FFHQ/CelebA at 256 px) while generated ones are sharp 1024 px
images: without a common size the head would learn "sharp means fake"."""
INPUT_SIZE = 224
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def prepare_face(
    image_bgr: np.ndarray,
    bbox: Sequence[int],
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Crop a face box [x, y, w, h] and return a 224x224 RGB uint8 image for the encoder.

    With rng (training only) the face also gets random JPEG compression, grayscale,
    blur and flips, applied the same way to real and generated faces.
    """
    h_img, w_img = image_bgr.shape[:2]
    x, y, w, h = (int(v) for v in bbox)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w_img, x + w), min(h_img, y + h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Empty face box {bbox} for image of size {w_img}x{h_img}")
    face = cv2.resize(image_bgr[y0:y1, x0:x1], (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)

    if rng is not None:
        face = _augment(face, rng)

    face = cv2.resize(face, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(face, cv2.COLOR_BGR2RGB)


def _augment(face: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.5:
        face = face[:, ::-1].copy()
    if rng.random() < 0.15:
        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        face = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if rng.random() < 0.2:
        face = cv2.GaussianBlur(face, (3, 3), float(rng.uniform(0.3, 1.2)))
    if rng.random() < 0.7:
        quality = int(rng.integers(50, 96))
        ok, buf = cv2.imencode(".jpg", face, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            face = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return face


def to_clip_tensor(faces_rgb: Sequence[np.ndarray]) -> torch.Tensor:
    """Stack 224x224 RGB uint8 faces into a normalized [N, 3, 224, 224] float tensor."""
    batch = np.stack(faces_rgb).astype(np.float32) / 255.0
    batch = (batch - CLIP_MEAN) / CLIP_STD
    return torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous()


def extract_features(encoder: nn.Module, pixels: torch.Tensor, layers: Sequence[int]) -> torch.Tensor:
    """Concatenate the CLS token of the given encoder layers (1-based, as in hidden_states)."""
    out = encoder(pixel_values=pixels, output_hidden_states=True)
    return torch.cat([out.hidden_states[i][:, 0] for i in layers], dim=1).float()


class AIFaceHead(nn.Module):
    """Standardize features, then a linear layer (hidden=0) or a one-hidden-layer MLP."""

    def __init__(self, in_dim: int, hidden: int = 0, dropout: float = 0.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(in_dim))
        self.register_buffer("std", torch.ones(in_dim))
        if hidden:
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, hidden), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(hidden, 1))
        else:
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net((features - self.mean) / self.std).squeeze(1)


class AIFaceDetector:
    """Gives each face a probability of being AI-generated."""

    def __init__(self, head_path: Path, device: torch.device):
        from transformers import CLIPVisionModel

        self.logger = logging.getLogger("inference.AIFaceDetector")
        ckpt = torch.load(head_path, map_location="cpu", weights_only=False)
        self.layers: List[int] = list(ckpt["layers"])
        self.threshold: float = float(ckpt["threshold"])
        self.head = AIFaceHead(ckpt["in_dim"], ckpt["hidden"])
        self.head.load_state_dict(ckpt["state_dict"])
        self.head.to(device).eval()

        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.encoder = CLIPVisionModel.from_pretrained(ckpt.get("clip_model", CLIP_MODEL_ID), torch_dtype=dtype)
        if "encoder_norms" in ckpt:  # LayerNorms tuned by scripts/finetune_ai_face_detector.py
            unexpected = self.encoder.load_state_dict(ckpt["encoder_norms"], strict=False).unexpected_keys
            if unexpected:
                raise ValueError(f"{head_path} has encoder weights this CLIP model does not: {unexpected[:3]}")
        self.encoder.to(device).eval()
        self.device, self.dtype = device, dtype
        self.logger.info(f"AI-generated face detector loaded from {head_path} "
                         f"(layers {self.layers}, threshold {self.threshold:.3f}) on {device}")

    @torch.no_grad()
    def predict(self, image_bgr: np.ndarray, bboxes: Sequence[Sequence[int]]) -> np.ndarray:
        """Probability that each face box is AI-generated."""
        if not bboxes:
            return np.zeros(0, dtype=np.float32)
        pixels = to_clip_tensor([prepare_face(image_bgr, b) for b in bboxes]).to(self.device, self.dtype)
        logits = self.head(extract_features(self.encoder, pixels, self.layers))
        return torch.sigmoid(logits).cpu().numpy()
