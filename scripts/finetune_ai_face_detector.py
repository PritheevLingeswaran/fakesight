"""Second training stage for the AI-generated face detector: tune CLIP's LayerNorm
weights together with the head, starting from the head.pt of train_ai_face_detector.py.

Only ~100k CLIP parameters change (LayerNorm scales and shifts), so the general CLIP
features are kept and the result is small enough to ship. Runs for a time budget on a
CUDA GPU, saves a checkpoint every few minutes to --ckpt-dir (e.g. Google Drive) and
resumes from it when started again:

    uv run python scripts/finetune_ai_face_detector.py --work /content/aiface \
        --ckpt-dir /content/drive/MyDrive/fakesight_ckpt --hours 3

Output: <ckpt-dir>/head_ft.pt, same format as head.pt plus "encoder_norms".
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_ai_face_detector as T  # noqa: E402
from inference.ai_image_detector import (  # noqa: E402
    CLIP_MODEL_ID, FACE_SIZE, AIFaceHead, extract_features, prepare_face, to_clip_tensor,
)

FULL_BOX = [0, 0, FACE_SIZE, FACE_SIZE]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # CPU only for tests
WORKERS = 2
log = T.log


# --------------------------------------------------------------------------- data
def load_faces(work: Path):
    """Memory-map every source's crops; returns arrays and a table of (source, row, label, split)."""
    mm = work / "mm"
    mm.mkdir(exist_ok=True)
    arrays, rows = [], []
    for s, (name, label, role, *_) in enumerate(T.SOURCES):
        if not (mm / f"{name}_groups.npy").exists():
            d = np.load(work / "crops" / f"{name}.npz")
            np.save(mm / f"{name}.npy", d["crops"])
            np.save(mm / f"{name}_groups.npy", d["groups"])  # written last: marks the source complete
        arrays.append(np.load(mm / f"{name}.npy", mmap_mode="r"))
        groups = np.load(mm / f"{name}_groups.npy")
        for j, g in enumerate(groups):
            rows.append((s, j, label, "heldout" if role == "heldout" else T.split_of(str(g))))
    table = np.array([(s, j, y) for s, j, y, _ in rows], dtype=np.int64)
    splits = np.array([sp for *_, sp in rows])
    return arrays, table, splits


class Faces(torch.utils.data.Dataset):
    def __init__(self, arrays, table, augment=False, jpeg=None):
        self.arrays, self.table, self.augment, self.jpeg = arrays, table, augment, jpeg

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        s, j, y = self.table[i]
        crop = np.ascontiguousarray(self.arrays[s][j])
        if self.jpeg:
            crop = cv2.imdecode(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg])[1], cv2.IMREAD_COLOR)
        face = prepare_face(crop, FULL_BOX, np.random.default_rng() if self.augment else None)
        return to_clip_tensor([face])[0], int(y)


def loader(ds, batch, shuffle):
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=WORKERS,
                                       pin_memory=DEVICE == "cuda", drop_last=shuffle,
                                       persistent_workers=shuffle and WORKERS > 0)


def autocast():
    return torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda")


# --------------------------------------------------------------------------- model
def norm_params(encoder):
    return {n: p for n, p in encoder.named_parameters() if "norm" in n}


@torch.no_grad()
def scores(encoder, head, layers, ds, batch):
    encoder.eval()
    head.eval()
    out = []
    for x, _ in loader(ds, batch * 2, False):
        with autocast():
            out.append(torch.sigmoid(head(extract_features(encoder, x.to(DEVICE, non_blocking=True), layers))).float())
    return torch.cat(out)


def best_threshold(p, y):
    ts = torch.linspace(0.05, 0.95, 91)
    accs = [T.balanced_acc(p, y, t) for t in ts]
    return float(ts[int(np.argmax(accs))]), float(max(accs))


def atomic_save(obj, path: Path):
    tmp_local = Path(tempfile.gettempdir()) / (path.name + ".tmp")
    torch.save(obj, tmp_local)
    tmp = path.with_suffix(path.suffix + ".tmp")
    shutil.copyfile(tmp_local, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=Path("/content/aiface"))
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=3.0, help="training time budget (across restarts)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save-minutes", type=float, default=10)
    ap.add_argument("--eval-minutes", type=float, default=30)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    global WORKERS
    WORKERS = args.workers
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)

    base_path = args.ckpt_dir / "head.pt"
    if not base_path.exists():
        shutil.copyfile(args.work / "head.pt", base_path)  # the frozen-CLIP baseline
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    layers = list(base["layers"])

    from transformers import CLIPVisionModel

    encoder = CLIPVisionModel.from_pretrained(CLIP_MODEL_ID).to(DEVICE)
    for p in encoder.parameters():
        p.requires_grad = False
    norms = norm_params(encoder)
    for p in norms.values():
        p.requires_grad = True
    head = AIFaceHead(base["in_dim"], base["hidden"], dropout=0.2).to(DEVICE)
    head.load_state_dict(base["state_dict"])
    log(f"tuning {sum(p.numel() for p in norms.values())} LayerNorm parameters + head; layers {layers}")

    arrays, table, splits = load_faces(args.work)
    train_ds = Faces(arrays, table[splits == "train"], augment=True)
    val_ds = Faces(arrays, table[splits == "val"])
    held_tab = table[splits == "heldout"]
    held_ds = Faces(arrays, held_tab)
    y_val = torch.from_numpy(table[splits == "val"][:, 2]).to(DEVICE)
    log(f"faces: train {len(train_ds)}, val {len(val_ds)}, held-out {len(held_ds)}")

    opt = torch.optim.AdamW([{"params": list(norms.values()), "weight_decay": 0.0},
                             {"params": head.parameters(), "weight_decay": 0.01}], lr=args.lr)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    loss_fn = nn.BCEWithLogitsLoss()
    state = {"step": 0, "elapsed": 0.0, "best_val": -1.0, "history": []}

    last_path = args.ckpt_dir / "last.pt"
    if last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        encoder.load_state_dict(ck["norms"], strict=False)
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        log(f"resumed at step {state['step']}, {state['elapsed'] / 3600:.2f} h done, best val {state['best_val']:.4f}")

    def save_last():
        atomic_save({"norms": {n: p.detach().cpu() for n, p in norms.items()}, "head": head.state_dict(),
                     "opt": opt.state_dict(), "scaler": scaler.state_dict(), "state": state}, last_path)

    def evaluate():
        p_val = scores(encoder, head, layers, val_ds, args.batch)
        threshold, val_acc = best_threshold(p_val, y_val)
        p_held = scores(encoder, head, layers, held_ds, args.batch)
        held = {}
        for s in np.unique(held_tab[:, 0]):
            m = torch.from_numpy(held_tab[:, 0] == s).to(DEVICE)
            held[T.SOURCES[s][0]] = float(((p_held[m] >= threshold).long() == 1).float().mean())
        rec = {"step": state["step"], "hours": round(state["elapsed"] / 3600, 2), "val_balanced_accuracy": val_acc,
               "threshold": threshold, "heldout_accuracy": held}
        state["history"].append(rec)
        log(f"eval {json.dumps(rec)}")
        if val_acc > state["best_val"]:
            state["best_val"] = val_acc
            atomic_save({**{k: base[k] for k in ("in_dim", "hidden", "layers", "clip_model", "face_size")},
                         "state_dict": {k: v.cpu() for k, v in head.state_dict().items()},
                         "encoder_norms": {n: p.detach().cpu() for n, p in norms.items()},
                         "threshold": threshold, "metrics": {"finetune": rec}}, args.ckpt_dir / "head_ft.pt")
            log(f"new best: saved {args.ckpt_dir / 'head_ft.pt'}")

    def final_report():
        """Score the best checkpoint on the test split and the held-out generators, like train_ai_face_detector."""
        ft_path = args.ckpt_dir / "head_ft.pt"
        best = torch.load(ft_path, map_location="cpu", weights_only=False)
        encoder.load_state_dict(best["encoder_norms"], strict=False)
        head.load_state_dict(best["state_dict"])
        thr = best["threshold"]
        mask = np.isin(splits, ["test", "heldout"])
        tab = table[mask]
        y = torch.from_numpy(tab[:, 2]).to(DEVICE)
        te = torch.from_numpy(splits[mask] == "test").to(DEVICE)
        metrics = {"head": "finetuned_layernorms", "threshold": thr, "history": state["history"], "per_source": {}}
        for view, jpeg in (("clean", None), ("jpeg75", 75)):
            p = scores(encoder, head, layers, Faces(arrays, tab, jpeg=jpeg), args.batch)
            metrics[f"test_{view}"] = {"balanced_accuracy": T.balanced_acc(p[te], y[te], thr),
                                       "accuracy": float(((p[te] >= thr).long() == y[te]).float().mean()),
                                       "auc": T.auc(p[te], y[te]), "n": int(te.sum())}
            for s in np.unique(tab[:, 0]):
                m = torch.from_numpy(tab[:, 0] == s).to(DEVICE)
                metrics["per_source"].setdefault(T.SOURCES[s][0], {})[view] = {
                    "accuracy": float(((p[m] >= thr).long() == y[m]).float().mean()), "n": int(m.sum())}
        best["metrics"] = metrics
        atomic_save(best, ft_path)
        (args.ckpt_dir / "metrics_ft.json").write_text(json.dumps(metrics, indent=1))
        log(f"final report: {json.dumps({k: v for k, v in metrics.items() if k != 'history'})}")

    if state["step"] == 0:
        evaluate()  # the baseline's own score, for comparison
    budget = args.hours * 3600
    warmup = 300
    last_save = last_eval = time.time()
    t0, elapsed0 = time.time(), state["elapsed"]
    train_dl = loader(train_ds, args.batch, True)
    done = False
    while not done:
        encoder.train()
        head.train()
        for x, y in train_dl:
            state["elapsed"] = elapsed0 + time.time() - t0
            if state["elapsed"] >= budget:
                done = True
                break
            frac = state["elapsed"] / budget
            lr = args.lr * min(1.0, (state["step"] + 1) / warmup) * 0.5 * (1 + np.cos(np.pi * frac))
            for g in opt.param_groups:
                g["lr"] = lr
            with autocast():
                logits = head(extract_features(encoder, x.to(DEVICE, non_blocking=True), layers))
                loss = loss_fn(logits.float(), y.to(DEVICE).float())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            state["step"] += 1
            if state["step"] % 200 == 0:
                log(f"step {state['step']} loss {loss.item():.4f} lr {lr:.2e} {state['elapsed'] / 3600:.2f} h")
            if time.time() - last_eval > args.eval_minutes * 60:
                evaluate()
                encoder.train()
                head.train()
                last_eval = time.time()
            if time.time() - last_save > args.save_minutes * 60:
                save_last()
                last_save = time.time()
    evaluate()
    save_last()
    log("time budget used up")
    final_report()


if __name__ == "__main__":
    main()
