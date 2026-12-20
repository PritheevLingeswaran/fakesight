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


def test_finetune_script_end_to_end(tmp_path, monkeypatch):
    """Fine-tune stage on a tiny random CLIP: trains, checkpoints, resumes, and its output
    loads in AIFaceDetector."""
    from transformers import CLIPVisionConfig, CLIPVisionModel

    sys.path.insert(0, str(ROOT / "scripts"))
    import train_ai_face_detector as T
    import finetune_ai_face_detector as F

    torch.manual_seed(0)
    tiny = CLIPVisionModel(CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                            num_attention_heads=2, image_size=224, patch_size=32))
    monkeypatch.setattr(CLIPVisionModel, "from_pretrained",
                        lambda *a, **k: _copy(tiny))
    monkeypatch.setattr(T, "SOURCES", [
        ("fake_src", T.FAKE, "train", None, None, 0),
        ("real_src", T.REAL, "train", None, None, 0),
        ("heldout_fake", T.FAKE, "heldout", None, None, 0),
    ])
    rng = np.random.default_rng(0)
    (tmp_path / "crops").mkdir()
    for name, base, n in [("fake_src", 200, 120), ("real_src", 50, 120), ("heldout_fake", 210, 20)]:
        crops = np.clip(rng.normal(base, 15, (n, FACE_SIZE, FACE_SIZE, 3)), 0, 255).astype(np.uint8)
        np.savez(tmp_path / "crops" / f"{name}.npz", crops=crops, groups=np.array([f"{name}{i}" for i in range(n)]))
    head = AIFaceHead(64, 0)
    torch.save({"state_dict": head.state_dict(), "in_dim": 64, "hidden": 0, "layers": [1, 2], "threshold": 0.5,
                "clip_model": "tiny", "face_size": FACE_SIZE}, tmp_path / "head.pt")

    ckpt_dir = tmp_path / "drive"
    argv = ["x", "--work", str(tmp_path), "--ckpt-dir", str(ckpt_dir), "--hours", "0.003",
            "--batch", "16", "--workers", "0", "--save-minutes", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    F.main()
    first = torch.load(ckpt_dir / "last.pt", weights_only=False)["state"]
    assert first["step"] > 0 and len(first["history"]) >= 2
    F.main()  # budget already used: resumes, evaluates once more, stops
    assert torch.load(ckpt_dir / "last.pt", weights_only=False)["state"]["step"] == first["step"]

    ft = torch.load(ckpt_dir / "head_ft.pt", weights_only=False)
    assert ft["metrics"]["test_clean"]["n"] > 0 and "heldout_fake" in ft["metrics"]["per_source"]
    assert (ckpt_dir / "metrics_ft.json").exists()
    assert ft["encoder_norms"] and set(ft) >= {"state_dict", "threshold", "layers", "in_dim"}
    from inference.ai_image_detector import AIFaceDetector
    detector = AIFaceDetector(ckpt_dir / "head_ft.pt", torch.device("cpu"))
    probs = detector.predict(np.full((300, 300, 3), 200, np.uint8), [[10, 10, 200, 200]])
    assert probs.shape == (1,) and 0 <= probs[0] <= 1


def _copy(model):
    import copy
    return copy.deepcopy(model)
