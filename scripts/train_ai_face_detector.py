"""Train the AI-generated face detector head (see src/inference/ai_image_detector.py).

Needs a CUDA GPU (Colab T4 is enough) and ~40 GB of disk. Every stage caches its
output in --work, so a rerun after a disconnect continues where it stopped:

    uv run python scripts/train_ai_face_detector.py --work /content/aiface

1. collect  - download real and AI-generated face images, find the face with the
              same YOLO detector as the app, keep a 160x160 crop
2. features - CLIP ViT-L/14 CLS tokens of several layers (2 augmented views per
              training face, clean + JPEG-75 views for evaluation)
3. train    - fit a few heads, pick the best on the validation split
4. report   - accuracy per source, including generators never seen in training;
              writes head.pt and metrics.json
"""

import argparse
import hashlib
import json
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import polars as pl
import requests
import torch
import torch.nn as nn
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import FACE_DETECTION_HF_URL, FACE_DETECTION_MODEL_PATH  # noqa: E402
from inference.ai_image_detector import (  # noqa: E402
    CLIP_MODEL_ID, FACE_SIZE, AIFaceHead, extract_features, prepare_face, to_clip_tensor,
)
from preprocessing.face_detector import FaceDetector  # noqa: E402

LAYERS = [8, 12, 16, 20, 24]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
REAL, FAKE = 0, 1

# name, label, role ("train" = split 80/10/10, "heldout" = test only), kind, args, max faces
SOURCES = [
    # AI-generated, used for training
    ("sfhq_t2i_flux_sdxl", FAKE, "train", "remote_zip", ("bitmind/SyntheticFacesHighQuality-T2I", "SyntheticFacesHighQuality.zip", "!DALLE3"), 9000),
    ("ffhq_flux1_dev", FAKE, "train", "parquet", ("bitmind/ffhq-256___FLUX.1-dev", 2), 6000),
    ("ffhq_sdxl", FAKE, "train", "parquet", ("bitmind/ffhq-256___stable-diffusion-xl-base-1.0", 2), 6000),
    ("celeba_flux1_dev", FAKE, "train", "parquet", ("bitmind/celeb-a-hq___FLUX.1-dev", 1), 4000),
    ("celeba_sdxl", FAKE, "train", "parquet", ("bitmind/celeb-a-hq___stable-diffusion-xl-base-1.0", 1), 4000),
    ("dff_sd15", FAKE, "train", "zip", ("OpenRL/DeepFakeFace", "text2img.zip"), 6000),
    # Unconditional face generators (FFHQ-like faces): the first head missed them (<5%)
    ("stylegan", FAKE, "train", "parquet_label", ("TheKernel01/140k-Real-and-Fake-Faces", "train", 2), 8000),
    ("diffface_ldm", FAKE, "train", "parquet", ("bitmind/DiffFace-LDM", 3), 6000),
    # Real, used for training
    ("ffhq_real", REAL, "train", "parquet", ("bitmind/ffhq-256", 6), 18000),
    ("celeba_real", REAL, "train", "parquet", ("bitmind/celeb-a-hq", 3), 10000),
    ("diffface_real", REAL, "train", "parquet", ("bitmind/DiffFace-Real", 1), 4000),
    ("imdb_wiki_real", REAL, "train", "zip", ("OpenRL/DeepFakeFace", "wiki.zip"), 8000),
    ("ffpp_real_video", REAL, "train", "ffpp_videos", ("bitmind/FaceForensicsC23", "FaceForensics++_C23.zip"), 1600),
    # Never trained on: how well does it handle generators it has not seen?
    ("heldout_dalle3", FAKE, "heldout", "remote_zip", ("bitmind/SyntheticFacesHighQuality-T2I", "SyntheticFacesHighQuality.zip", "DALLE3"), 1500),
    ("heldout_gemini", FAKE, "heldout", "parquet", ("Falah/images_gemini", 1), 100),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def split_of(group: str) -> str:
    h = int(hashlib.md5(group.encode()).hexdigest(), 16) % 10
    return "val" if h == 8 else "test" if h == 9 else "train"


# ----------------------------------------------------------------------- sources
def parquet_files(repo, split_prefix="train"):
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    return sorted(f for f in files if f.endswith(".parquet") and f.split("/")[-1].startswith(f"{split_prefix}-"))


def iter_parquet(repo, n_shards, label_filter=None, split_prefix="train"):
    for f in parquet_files(repo, split_prefix)[:n_shards]:
        path = hf_hub_download(repo, f, repo_type="dataset")
        df = pl.read_parquet(path)
        if label_filter is not None:
            df = df.filter(pl.col("label") == label_filter)
        for i, b in enumerate(df["image"].struct.field("bytes")):
            yield f"{f}:{i}", b


def keep_names(names, name_filter):
    """Image names containing name_filter, or not containing it when it starts with "!"."""
    neg, key = name_filter.startswith("!"), name_filter.lstrip("!")
    return [n for n in names if n.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) and (key in n) != neg]


def iter_zip(repo, filename, limit, rng, name_filter=""):
    path = hf_hub_download(repo, filename, repo_type="dataset")
    with zipfile.ZipFile(path) as zf:
        names = keep_names(zf.namelist(), name_filter)
        log(f"  {filename}: {len(names)} images, e.g. {names[:3]}")
        for n in rng.permutation(names)[: limit * 2]:
            yield n, zf.read(n)


def cdn_url(repo, filename):
    """Resolve the Hub URL once to its storage URL: the Hub rate-limits per request (HTTP 429),
    the storage URL does not. It is signed and expires, so callers re-resolve on errors."""
    with requests.get(hf_hub_url(repo, filename, repo_type="dataset"), headers={"Range": "bytes=0-0"},
                      stream=True, timeout=60) as r:
        r.raise_for_status()
        return r.url


def iter_remote_zip(repo, filename, name_filter, limit, rng):
    """Read only the needed members of a huge zip with HTTP range requests."""
    from remotezip import RemoteZip

    with RemoteZip(cdn_url(repo, filename)) as rz:
        names = keep_names(rz.namelist(), name_filter)
    log(f"  {filename} [{name_filter}]: {len(names)} images, e.g. {names[:3]}")
    local = threading.local()

    def read(n):
        for attempt in range(5):
            try:
                if getattr(local, "rz", None) is None:
                    local.rz = RemoteZip(cdn_url(repo, filename))
                return n, local.rz.read(n)
            except Exception as e:  # expired URL or network hiccup: reopen and retry
                local.rz = None
                if attempt == 4:
                    log(f"  skip {n}: {e}")
                time.sleep(2 ** attempt)
        return n, None

    pool = ThreadPoolExecutor(8)
    try:
        for n, data in pool.map(read, list(rng.permutation(names)[: int(limit * 1.3)])):
            if data is not None:
                yield n, data
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def iter_ffpp_real_frames(repo, filename, limit, rng, frames_per_video=8):
    """Frames of the real (unmanipulated) FaceForensics++ videos; group = video."""
    from remotezip import RemoteZip

    tmp = Path("/tmp/ffpp_video.mp4")
    with RemoteZip(cdn_url(repo, filename)) as rz:
        videos = [n for n in rz.namelist()
                  if n.lower().endswith(".mp4") and ("/real/" in n.lower() or "original" in n.lower())]
        log(f"  {filename}: {len(videos)} real videos, e.g. {videos[:2]}")
        for v in rng.permutation(videos)[: limit // frames_per_video + 5]:
            tmp.write_bytes(rz.read(v))
            cap = cv2.VideoCapture(str(tmp))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            for k, idx in enumerate(np.linspace(0, total - 1, frames_per_video).astype(int)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if ok:
                    yield f"{v}#{k}", frame, v
            cap.release()


def _with_fallback(primary, fallback):
    """Range reads of huge zips can fail on some networks: use a smaller source instead."""
    try:
        yield from primary()
    except Exception as e:
        log(f"  range download failed ({e!r}); using the fallback source")
        yield from fallback()


def iter_source(kind, args, limit, rng):
    """Yields (item_id, BGR image, group)."""
    if kind == "parquet":
        it = iter_parquet(*args)
    elif kind == "parquet_label":
        repo, split_prefix, n = args
        it = iter_parquet(repo, n, label_filter=1, split_prefix=split_prefix)
    elif kind == "zip":
        it = iter_zip(*args, limit, rng)
    elif kind == "remote_zip":
        it = _with_fallback(lambda: iter_remote_zip(*args, limit, rng),
                            lambda: iter_zip(args[0], "small-sample.zip", limit, rng, args[2]))
    elif kind == "ffpp_videos":
        yield from _with_fallback(lambda: iter_ffpp_real_frames(*args, limit, rng), lambda: iter([]))
        return
    else:
        raise ValueError(kind)
    for item_id, data in it:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            yield item_id, img, item_id


# ----------------------------------------------------------------------- stages
def collect(work: Path, detector: FaceDetector):
    rng = np.random.default_rng(0)
    for name, label, role, kind, args, limit in SOURCES:
        out = work / "crops" / f"{name}.npz"
        if out.exists():
            continue
        log(f"collect {name} (up to {limit})")
        crops, groups, batch = [], [], []

        def flush():
            dets = detector.detect_faces_batch([b[1] for b in batch])
            for (_, img, group), d in zip(batch, dets):
                if d and len(crops) < limit:
                    x, y, w, h = d[0]["bbox"]
                    # Same first step as prepare_face(): the face box shrunk to FACE_SIZE
                    crops.append(cv2.resize(img[max(0, y):y + h, max(0, x):x + w], (FACE_SIZE, FACE_SIZE),
                                            interpolation=cv2.INTER_AREA))
                    groups.append(group)
            batch.clear()

        for item in iter_source(kind, args, limit, rng):
            batch.append(item)
            if len(batch) == 32:
                before = len(crops)
                flush()
                if len(crops) // 1000 > before // 1000:
                    log(f"  {name}: {len(crops)} faces so far")
                if len(crops) >= limit:
                    break
        if batch:
            flush()
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, crops=np.array(crops, dtype=np.uint8).reshape(-1, FACE_SIZE, FACE_SIZE, 3),
                 groups=np.array(groups), label=label, role=role)
        log(f"  {name}: {len(crops)} faces")


@torch.no_grad()
def features(work: Path):
    out = work / "features.npz"
    if out.exists():
        return
    from transformers import CLIPVisionModel

    encoder = CLIPVisionModel.from_pretrained(CLIP_MODEL_ID, torch_dtype=DTYPE).to(DEVICE).eval()
    rng = np.random.default_rng(1)
    feats, meta = [], []

    def run(faces):
        x = to_clip_tensor(faces).to(DEVICE, DTYPE)
        return extract_features(encoder, x, LAYERS).half().cpu().numpy()

    full_box = [0, 0, FACE_SIZE, FACE_SIZE]
    for name, label, role, *_ in SOURCES:
        d = np.load(work / "crops" / f"{name}.npz")
        crops, groups = d["crops"], d["groups"]
        splits = [("heldout" if role == "heldout" else split_of(str(g))) for g in groups]
        log(f"features {name}: {len(crops)} faces")
        for start in range(0, len(crops), 128):
            idx = range(start, min(start + 128, len(crops)))
            train_idx = [i for i in idx if splits[i] == "train"]
            eval_idx = [i for i in idx if splits[i] != "train"]
            views = {
                "aug1": (train_idx, [prepare_face(crops[i], full_box, rng) for i in train_idx]),
                "aug2": (train_idx, [prepare_face(crops[i], full_box, rng) for i in train_idx]),
                "clean": (eval_idx, [prepare_face(crops[i], full_box) for i in eval_idx]),
                "jpeg75": (eval_idx, [prepare_face(cv2.imdecode(cv2.imencode(
                    ".jpg", crops[i], [cv2.IMWRITE_JPEG_QUALITY, 75])[1], cv2.IMREAD_COLOR), full_box)
                    for i in eval_idx]),
            }
            for view, (rows, faces) in views.items():
                if rows:
                    feats.append(run(faces))
                    meta += [(name, label, splits[i], view) for i in rows]
    meta = np.array(meta)
    np.savez(out, x=np.concatenate(feats), source=meta[:, 0], y=meta[:, 1].astype(np.int64),
             split=meta[:, 2], view=meta[:, 3])
    log(f"features: {len(meta)} rows")


def fit_head(x_tr, y_tr, x_va, y_va, cols, hidden, dropout, epochs=30):
    x_tr, x_va = x_tr[:, cols], x_va[:, cols]
    head = AIFaceHead(len(cols), hidden, dropout).to(DEVICE)
    head.mean.copy_(x_tr.mean(0))
    head.std.copy_(x_tr.std(0) + 1e-6)
    pos = y_tr.float().mean()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - pos) / pos)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state = -1.0, None
    for _ in range(epochs):
        head.train()
        perm = torch.randperm(len(x_tr), device=DEVICE)
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            loss = loss_fn(head(x_tr[b]), y_tr[b].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        acc = balanced_acc(predict(head, x_va), y_va, 0.5)
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, best


@torch.no_grad()
def predict(head, x):
    head.eval()
    return torch.sigmoid(torch.cat([head(x[i:i + 4096]) for i in range(0, len(x), 4096)]))


def balanced_acc(p, y, t):
    pred = p >= t
    return float(((pred[y == 1]).float().mean() + (~pred[y == 0]).float().mean()) / 2)


def auc(p, y):
    p, y = p.cpu().numpy(), y.cpu().numpy()
    ranks = np.empty(len(p))
    ranks[np.argsort(p)] = np.arange(1, len(p) + 1)
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def train_and_report(work: Path):
    torch.manual_seed(0)
    d = np.load(work / "features.npz")
    x = torch.from_numpy(d["x"].astype(np.float32)).to(DEVICE)
    y = torch.from_numpy(d["y"]).to(DEVICE)
    split, view, source = d["split"], d["view"], d["source"]
    tr = torch.from_numpy(split == "train").to(DEVICE)
    va = torch.from_numpy((split == "val") & (view == "clean")).to(DEVICE)
    dim = x.shape[1] // len(LAYERS)
    last = list(range((len(LAYERS) - 1) * dim, len(LAYERS) * dim))
    every = list(range(x.shape[1]))
    candidates = {
        "linear_last_layer": (last, 0, 0.0),
        "linear_all_layers": (every, 0, 0.2),
        "mlp_all_layers": (every, 512, 0.5),
    }
    results = {}
    for name, (cols, hidden, dropout) in candidates.items():
        head, val_acc = fit_head(x[tr], y[tr], x[va], y[va], cols, hidden, dropout)
        results[name] = (head, cols, hidden, val_acc)
        log(f"head {name}: val balanced accuracy {val_acc:.4f}")
    best_name = max(results, key=lambda k: results[k][3])
    head, cols, hidden, _ = results[best_name]

    # Threshold: best balanced accuracy on the validation split
    p_va = predict(head, x[va][:, cols])
    ts = torch.linspace(0.05, 0.95, 91)
    threshold = float(ts[int(np.argmax([balanced_acc(p_va, y[va], t) for t in ts]))])

    metrics = {"head": best_name, "threshold": threshold,
               "val_balanced_accuracy": {k: v[3] for k, v in results.items()}, "per_source": {}}
    for v in ("clean", "jpeg75"):
        te = torch.from_numpy((split == "test") & (view == v)).to(DEVICE)
        p = predict(head, x[te][:, cols])
        metrics[f"test_{v}"] = {"balanced_accuracy": balanced_acc(p, y[te], threshold),
                                "accuracy": float(((p >= threshold).long() == y[te]).float().mean()),
                                "auc": auc(p, y[te]), "n": int(te.sum())}
        for s in np.unique(source):
            m = torch.from_numpy((source == s) & (view == v) & np.isin(split, ["test", "heldout"])).to(DEVICE)
            if int(m.sum()) == 0:
                continue
            ps = predict(head, x[m][:, cols])
            correct = ((ps >= threshold).long() == y[m]).float().mean()
            metrics["per_source"].setdefault(str(s), {})[v] = {"accuracy": float(correct), "n": int(m.sum())}
    log(json.dumps(metrics, indent=1))

    # Final head: same recipe, trained on train + val
    trva = tr | torch.from_numpy(split == "val").to(DEVICE)
    final, _ = fit_head(x[trva], y[trva], x[va], y[va], cols, hidden, candidates[best_name][2])
    keep_layers = LAYERS if cols == every else [LAYERS[-1]]
    torch.save({"state_dict": final.cpu().state_dict(), "in_dim": len(cols), "hidden": hidden,
                "layers": keep_layers, "threshold": threshold, "clip_model": CLIP_MODEL_ID,
                "face_size": FACE_SIZE, "metrics": metrics}, work / "head.pt")
    (work / "metrics.json").write_text(json.dumps(metrics, indent=1))
    log(f"saved {work / 'head.pt'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=Path("/content/aiface"))
    ap.add_argument("--collect-only", action="store_true", help="only download and crop the faces")
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if DEVICE == "cpu":
        log("No CUDA GPU: this will be very slow")

    if not FACE_DETECTION_MODEL_PATH.exists():
        FACE_DETECTION_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(FACE_DETECTION_HF_URL, FACE_DETECTION_MODEL_PATH)
    detector = FaceDetector(str(FACE_DETECTION_MODEL_PATH), device=DEVICE)
    collect(args.work, detector)
    del detector
    if args.collect_only:
        return
    features(args.work)
    train_and_report(args.work)


if __name__ == "__main__":
    main()
