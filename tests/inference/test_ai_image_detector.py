"""AI-generated face detector: shared preprocessing and the training script, end to end
on CPU with synthetic faces and a tiny stand-in for the CLIP encoder."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from inference.ai_image_detector import AIFaceHead, FACE_SIZE, INPUT_SIZE, prepare_face  # noqa: E402


def load_training_script():
    spec = importlib.util.spec_from_file_location("train_ai_face_detector", ROOT / "scripts" / "train_ai_face_detector.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prepare_face_shape_and_clamping():
    image = np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    face = prepare_face(image, [350, 250, 100, 100])  # box runs off the image: clamped
    assert face.shape == (INPUT_SIZE, INPUT_SIZE, 3) and face.dtype == np.uint8
    aug = prepare_face(image, [10, 10, 120, 150], rng=np.random.default_rng(1))
    assert aug.shape == (INPUT_SIZE, INPUT_SIZE, 3)
    with pytest.raises(ValueError):
        prepare_face(image, [500, 500, 10, 10])


class TinyEncoder(torch.nn.Module):
    """Stands in for CLIPVisionModel: CLS token = mean colour, repeated per layer."""

    def forward(self, pixel_values, output_hidden_states=True):
        token = pixel_values.mean(dim=(2, 3))[:, None, :]  # [N, 1, 3], linear in brightness
        return SimpleNamespace(hidden_states=[token] * 25)


def test_training_script_end_to_end(tmp_path, monkeypatch):
    t = load_training_script()
    monkeypatch.setattr(t, "SOURCES", [
        ("fake_src", t.FAKE, "train", None, None, 0),
        ("real_src", t.REAL, "train", None, None, 0),
        ("heldout_fake", t.FAKE, "heldout", None, None, 0),
    ])
    rng = np.random.default_rng(0)
    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()
    # "AI" faces are bright, real faces dark: trivially separable
    for name, base, n in [("fake_src", 190, 300), ("real_src", 60, 300), ("heldout_fake", 210, 40)]:
        crops = np.clip(rng.normal(base, 20, (n, FACE_SIZE, FACE_SIZE, 3)), 0, 255).astype(np.uint8)
        np.savez(crops_dir / f"{name}.npz", crops=crops, groups=np.array([f"{name}{i}" for i in range(n)]))

    import transformers
    monkeypatch.setattr(transformers.CLIPVisionModel, "from_pretrained", lambda *a, **k: TinyEncoder())
    t.features(tmp_path)
    t.train_and_report(tmp_path)

    ckpt = torch.load(tmp_path / "head.pt", weights_only=False)
    m = ckpt["metrics"]
    assert m["test_clean"]["balanced_accuracy"] > 0.95
    assert m["per_source"]["heldout_fake"]["clean"]["accuracy"] > 0.9
    assert set(ckpt) >= {"state_dict", "in_dim", "hidden", "layers", "threshold", "clip_model"}

    # The app loads it the same way AIFaceDetector does
    head = AIFaceHead(ckpt["in_dim"], ckpt["hidden"])
    head.load_state_dict(ckpt["state_dict"])
    head.eval()
    bright = torch.full((1, 3, 8, 8), 1.5)
    out = TinyEncoder()(bright).hidden_states
    feats = torch.cat([out[i][:, 0] for i in ckpt["layers"]], dim=1)
    assert torch.sigmoid(head(feats)).item() > ckpt["threshold"]
