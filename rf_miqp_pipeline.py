"""YOLO26n + RF + MIQP in one file: hyperparameter optimization, tuned training, live counting with SQL logging.

Stages (each resumable; every finished training is cached under WORK):
  optimize   PDF Algorithm 2 with the RF + MIQP proposal (eq. 18): N0 Latin-hypercube trials, then ROUNDS rounds of
             random-forest surrogate -> exact MIQP over its leaf boxes (SCIP) -> train YOLO26n -> evaluate
  final      the best RF + MIQP configuration re-trained on SEEDS (PDF Part 9): mean +/- SE of the objective, the
             best seed evaluated once on the held-out test set and exported to ONNX; writes WORK/tuned.json
  run        live counting with the tuned model: ByteTrack + line crossing on a video file, RTSP stream or camera;
             one SQL row per counted bottle (login placeholders in SQL below), optional Ignition Web Dev post,
             optional annotated stream pushed back to MediaMTX for the Ignition Inline Frame
  all        optimize -> final -> run (run only when --source is given)

  python rf_miqp_pipeline.py             # interactive stage menu
  python rf_miqp_pipeline.py optimize
  python rf_miqp_pipeline.py optimize --device 0  # use CUDA GPU 0
  python rf_miqp_pipeline.py final
  python rf_miqp_pipeline.py final --from-study "../Paramter Optimization/results_e20o/final.json"
  python rf_miqp_pipeline.py run --source rtsp://localhost:8554/cam1 --publish rtsp://localhost:8554/cam1_det
         --ignition-url http://localhost:8088/system/webdev/PDA_TRACK/count --ignition-camera cam1
  python rf_miqp_pipeline.py run --source 0 --device 0  # live camera on CUDA GPU 0
  python rf_miqp_pipeline.py all --quick --source C:/Users/austi/Videos/conveyor_demo.mp4   # smoke test, minutes
  # During training, type pause or resume in the terminal; pausing takes effect after the current epoch.
  # --device defaults to auto: use CUDA when available, otherwise CPU. RF and MIQP remain CPU workloads.

Objective (PDF): y = mAP50-95 - BETA * MAE_count on the validation set, counts taken at the confidence that
maximises F1. Search space u = (log10 lr0, momentum, log10 weight_decay, mosaic, hsv_v, z_320, z_480, z_SGD,
z_AdamW) with one-hot z and the latency constraint z_s = 0 for any image size > 10 ms.

Environment: ultralytics with PyTorch (CUDA-enabled build for GPU use), scikit-learn, scipy, pyscipopt,
opencv-python, lap; sqlalchemy + pyodbc for SQL; ffmpeg on PATH for --publish.
"""
import argparse
import json
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ============================================================================ configuration
HERE = Path(__file__).resolve().parent


def _first_existing(*paths):
    for p in paths:
        if p and p.exists():
            return p
    return None

def _find_dataset_dir():
    search_roots = [HERE, HERE.parent, Path.home() / "Downloads", Path.cwd(), Path.home()]
    for root in search_roots:
        if not root.exists():
            continue
        for candidate in sorted(root.rglob("data.yaml"), key=lambda p: str(p).lower()):
            parent = candidate.parent
            name = parent.name.lower()
            if "bottle" in name or "bottle" in str(parent.parent).lower():
                return parent
        for folder in sorted(root.rglob("bottle-detection-conveyor.v16i.yolo26"), key=lambda p: str(p).lower()):
            return folder
    return HERE / "datasets" / "bottle-split"

def _find_weight_path():
    search_roots = [HERE, HERE.parent, Path.home() / "Downloads", Path.cwd(), Path.home()]
    for root in search_roots:
        if not root.exists():
            continue
        for candidate in sorted(root.rglob("*.pt"), key=lambda p: str(p).lower()):
            name = candidate.name.lower()
            if "yolo26n" in name or "yolov8n" in name or "yolo" in name:
                return candidate
    return HERE / "weights" / "yolo26n.pt"

ROOT = _first_existing(HERE.parent, HERE) or Path.home()
DATA = _find_dataset_dir()
WEIGHTS = _find_weight_path()
WORK = HERE / "runs"

# SQL database on another computer. Replace every <...> placeholder (or pass --sql-config a JSON file with the
# same keys). The password can stay a placeholder here when the PDA_SQL_PASSWORD environment variable is set.
# dialect: mssql+pyodbc (SQL Server, 1433), mysql+pymysql (MySQL, 3306), postgresql+psycopg2 (PostgreSQL, 5432).
SQL = {
    "enabled": True,
    "dialect": "mssql+pyodbc",
    "host": "10.106.13.229",             # the SQL Server computer's Wi-Fi / Ethernet IPv4
    "port": 1433,
    "database": "SensorDatabase",
    "username": "test",                  # SQL Server login (ignored when trusted_connection is True)
    "password": "<SQL_PASSWORD>",        # leave the placeholder and set PDA_SQL_PASSWORD instead
    "trusted_connection": False,         # True = this PC's Windows login (works on the SQL Server PC itself)
    "odbc_driver": "ODBC Driver 18 for SQL Server",             # falls back to Driver 17 / built-in "SQL Server"
    "encrypt": True,
    "trust_server_certificate": True,
    "table": "bottle_counts",
    "flush_interval_s": 2,
}
PASSWORD_ENV = "PDA_SQL_PASSWORD"

# Search space (PDF Part 1)
LO = np.array([-4.0, 0.80, -5.0, 0.0, 0.0])
HI = np.array([-2.0, 0.98, -3.0, 1.0, 0.6])
IMG = [320, 480]
OPT = ["SGD", "AdamW"]
D = 5 + len(IMG) + len(OPT)
IZ = 5 + len(IMG)                                               # first optimizer column
LATENCY_LIMIT_MS = 10.0                                         # 100 FPS
LATENCY_MS = {320: 6.42, 480: 13.92}                            # YOLO26n ONNX Runtime, batch 1, this CPU

# Study settings (the e20o study)
N0, ROUNDS, SEEDS, EPOCHS = 12, 18, (1, 2, 3, 4, 5, 6), 1000
BETA = 0.5                                                      # y = mAP50-95 - BETA * MAE_count
KAPPA0, GAMMA = 2.0, 0.9                                        # kappa_i = KAPPA0 * GAMMA**i (PDF Part 6)


# ============================================================================ encoding
def decode(u):
    u = np.asarray(u, float); x = np.clip(u[:5], LO, HI)
    return {"lr0": float(10 ** x[0]), "momentum": float(x[1]), "weight_decay": float(10 ** x[2]),
            "mosaic": float(x[3]), "hsv_v": float(x[4]),
            "imgsz": IMG[int(np.argmax(u[5:IZ]))], "optimizer": OPT[int(np.argmax(u[IZ:]))]}


def encode(cfg):
    x = [np.log10(cfg["lr0"]), cfg["momentum"], np.log10(cfg["weight_decay"]), cfg["mosaic"], cfg["hsv_v"]]
    z = [1.0 if s == cfg["imgsz"] else 0.0 for s in IMG] + [1.0 if o == cfg["optimizer"] else 0.0 for o in OPT]
    return np.array(x + z)


def random_feasible(n, rng):
    """Uniform points that satisfy the one-hot and latency constraints."""
    feasible = [s for s in IMG if LATENCY_MS[s] <= LATENCY_LIMIT_MS]
    x = LO + rng.random((n, 5)) * (HI - LO)
    img = np.zeros((n, len(IMG))); img[np.arange(n), [IMG.index(s) for s in rng.choice(feasible, n)]] = 1
    opt = np.zeros((n, len(OPT))); opt[np.arange(n), rng.integers(0, len(OPT), n)] = 1
    return np.hstack([x, img, opt])


def latin_hypercube(n, seed=0):
    """PDF Part 2: LHS over the continuous axes, categorical sampled uniformly over feasible options."""
    from scipy.stats import qmc
    u = random_feasible(n, np.random.default_rng(seed))
    u[:, :5] = LO + qmc.LatinHypercube(d=5, seed=seed).random(n) * (HI - LO)
    return u


def cfg_key(cfg, seed):
    c = {k: (round(v, 8) if isinstance(v, float) else v) for k, v in cfg.items()}
    return json.dumps({**c, "seed": seed}, sort_keys=True)


# ============================================================================ metrics
def load_gt(label_dir, names, w=640, h=640):
    """YOLO txt labels -> {name: (N, 4) xyxy pixels}. The dataset's images are 640 x 640."""
    gt = {}
    for n in names:
        rows = [l.split() for l in open(label_dir / (Path(n).stem + ".txt")) if l.strip()]
        a = np.array([[float(v) for v in r[1:5]] for r in rows], dtype=np.float32).reshape(-1, 4)
        cx, cy, bw, bh = a.T
        gt[n] = np.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], 1)
    return gt


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(pred, gt, thr):
    """Greedy COCO-style matching by descending score: per prediction (score, is_tp, iou)."""
    pred = pred[np.argsort(-pred[:, 4])] if len(pred) else pred.reshape(0, 5)
    ious = iou_matrix(pred[:, :4], gt); used = np.zeros(len(gt), bool); out = []
    for i in range(len(pred)):
        j, best = -1, thr
        for k in range(len(gt)):
            if not used[k] and ious[i, k] >= best:
                j, best = k, ious[i, k]
        if j >= 0:
            used[j] = True
        out.append((pred[i, 4], j >= 0, ious[i, j] if j >= 0 else 0.0))
    return out


def average_precision(preds, gts, thr):
    """COCO 101-point interpolated AP at one IoU threshold."""
    recs = sorted((m for n in gts for m in match(preds[n], gts[n], thr)), key=lambda r: -r[0])
    if not recs:
        return 0.0
    npos = sum(len(g) for g in gts.values())
    tp = np.cumsum([r[1] for r in recs]); fp = np.cumsum([not r[1] for r in recs])
    rec = tp / max(npos, 1); prec = np.maximum.accumulate((tp / (tp + fp))[::-1])[::-1]
    return float(np.mean([prec[rec >= t].max() if (rec >= t).any() else 0 for t in np.linspace(0, 1, 101)]))


def counts_at(preds, gts, conf, thr=0.5):
    tp = fp = fn = 0
    for n in gts:
        p = preds[n]; m = match(p[p[:, 4] >= conf], gts[n], thr)
        t = sum(r[1] for r in m); tp += t; fp += len(m) - t; fn += len(gts[n]) - t
    return tp, fp, fn


def best_f1_conf(preds, gts):
    """Confidence threshold that maximises F1 @ IoU 0.5."""
    best = (-1, 0.25)
    for c in np.unique(np.round(np.concatenate([p[:, 4] for p in preds.values() if len(p)] + [[0.5]]), 3)):
        tp, fp, fn = counts_at(preds, gts, c)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best[0]:
            best = (f1, float(c))
    return best[1]


def score(preds, gts, conf):
    """mAP50-95, AP50, P / R and the per-frame counting error at a fixed confidence -> objective y."""
    tp, fp, fn = counts_at(preds, gts, conf)
    mae = float(np.mean([abs(int((preds[n][:, 4] >= conf).sum()) - len(gts[n])) for n in gts]))
    ap = float(np.mean([average_precision(preds, gts, t) for t in np.arange(0.5, 0.96, 0.05)]))
    return {"mAP50_95": ap, "AP50": average_precision(preds, gts, 0.5), "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1), "mae_count": mae, "y": ap - BETA * mae, "conf": conf}


# ============================================================================ train and evaluate (PDF Part 3)
@dataclass
class Params:
    work: Path = WORK
    device: str = "cpu"
    n0: int = N0
    rounds: int = ROUNDS
    seeds: tuple = SEEDS
    epochs: int = EPOCHS
    fraction: float = 1.0          # share of the training set used (quick mode: 0.1)
    eval_limit: int = 0            # 0 = every val / test image


class TrainingPauseController:
    def __init__(self):
        self._condition = threading.Condition()
        self._pause_requested = False
        self._paused = False
        self._listener = threading.Thread(target=self._read_commands, daemon=True)
        print("[training control] Type pause, resume, or status and press Enter.", flush=True)
        self._listener.start()

    def _read_commands(self):
        while True:
            try:
                command = input().strip().lower()
            except EOFError:
                return

            with self._condition:
                if command == "pause":
                    if self._pause_requested:
                        print("[training control] Pause already requested.", flush=True)
                    else:
                        self._pause_requested = True
                        print("[training control] Pause requested; it will take effect after this epoch.", flush=True)
                elif command in ("resume", "continue"):
                    if self._pause_requested:
                        self._pause_requested = False
                        self._condition.notify_all()
                        print("[training control] Resume requested.", flush=True)
                    else:
                        print("[training control] Training is not paused.", flush=True)
                elif command == "status":
                    if self._paused:
                        state = "paused"
                    elif self._pause_requested:
                        state = "pause requested; waiting for the current epoch to finish"
                    else:
                        state = "running"
                    print(f"[training control] Training is {state}.", flush=True)
                else:
                    print("[training control] Use pause, resume, or status.", flush=True)

    def on_epoch_end(self, trainer):
        with self._condition:
            if not self._pause_requested:
                return
            self._paused = True
            print(f"[training control] Paused after epoch {trainer.epoch + 1}. Type resume to continue.", flush=True)
            while self._pause_requested:
                self._condition.wait()
            self._paused = False
            print("[training control] Training resumed.", flush=True)


_training_pause_controller = None


def training_pause_controller():
    global _training_pause_controller
    if _training_pause_controller is None:
        _training_pause_controller = TrainingPauseController()
    return _training_pause_controller


def split_names(d, split, limit=0):
    image_dir = d / split / "images"

    if not image_dir.exists():
        raise FileNotFoundError(
            f"Image directory does not exist: {image_dir}"
        )

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    names = sorted(
        p.name for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )

    if not names:
        raise RuntimeError(
            f"No images found in {image_dir}. "
            f"Check your dataset directory and split configuration."
        )

    if limit:
        names = names[:limit]

    print(f"[dataset] {split}: {len(names)} images found")

    return names



def predict(weights, img_dir, names, imgsz, device):
    from ultralytics import YOLO
    model, out = YOLO(str(weights)), {}
    for n in names:
        b = model.predict(str(img_dir / n), imgsz=imgsz, conf=0.001, iou=0.7, max_det=100,
                          device=device, verbose=False)[0].boxes
        out[n] = np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy()] if len(b) else np.zeros((0, 5))
    return out


def evaluate(weights, d, split, imgsz, limit, device, conf=None):
    names = split_names(d, split, limit); gts = load_gt(d / split / "labels", names)
    preds = predict(weights, d / split / "images", names, imgsz, device)
    return score(preds, gts, best_f1_conf(preds, gts) if conf is None else conf)


def train_and_evaluate(cfg, seed, tag, P):
    """One YOLO26n training run with configuration cfg -> objective y on val. Cached by (cfg, seed)."""
    db_path = P.work / "trials.json"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = json.loads(db_path.read_text()) if db_path.exists() else {}
    key = cfg_key(cfg, seed)
    if key in db:
        return db[key]
    from ultralytics import YOLO
    t0 = time.time()
    model = YOLO(str(WEIGHTS))
    model.add_callback("on_train_epoch_end", training_pause_controller().on_epoch_end)
    model.train(data=str(DATA / "data.yaml"), imgsz=cfg["imgsz"], epochs = P.epochs, batch=150, device=P.device,
                workers=4, seed=seed, deterministic=True, cache="ram", plots=False, val=False, verbose=False,
                fraction=P.fraction, lr0=cfg["lr0"], momentum=cfg["momentum"], weight_decay=cfg["weight_decay"],
                mosaic=cfg["mosaic"], hsv_v=cfg["hsv_v"], optimizer=cfg["optimizer"],
                close_mosaic=round(0.25 * P.epochs), warmup_epochs=0.125 * P.epochs,
                project=str(P.work / "trials"), name=tag, exist_ok=True)
    weights = Path(model.trainer.save_dir) / "weights" / "last.pt"
    res = {"tag": tag, "cfg": cfg, "seed": seed, "train_sec": time.time() - t0, "weights": str(weights),
           **evaluate(weights, DATA, "valid", cfg["imgsz"], P.eval_limit, P.device)}
    db = json.loads(db_path.read_text()) if db_path.exists() else {}
    db[key] = res; db_path.write_text(json.dumps(db, indent=1))
    print(f"[trial] {tag:12s} y={res['y']:.4f} mAP50-95={res['mAP50_95']:.4f} MAE={res['mae_count']:.3f} "
          f"({res['train_sec'] / 60:.1f} min)  {cfg}", flush=True)
    return res


# ============================================================================ RF + MIQP (PDF eqs. 9-18)
def zscore(y):
    y = np.asarray(y, float); s = y.std()
    return (y - y.mean()) / (s if s > 0 else 1.0)


def kappa(i):
    return KAPPA0 * GAMMA ** i


def fit_rf(U, ys):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=100, max_depth=5, min_samples_leaf=2, random_state=0).fit(U, ys)


def leaf_boxes(tree, a, b, eps=1e-6):
    """PDF Algorithm 1: depth-first traversal -> (L, U, v) for every leaf."""
    t = tree.tree_; out = []

    def rec(node, L, U):
        if t.children_left[node] == -1:
            out.append((L.copy(), U.copy(), float(t.value[node].ravel()[0]))); return
        j, th = t.feature[node], t.threshold[node]
        U2 = U.copy(); U2[j] = min(U[j], th); rec(t.children_left[node], L, U2)
        L2 = L.copy(); L2[j] = max(L[j], th + eps); rec(t.children_right[node], L2, U)

    rec(0, np.asarray(a, float), np.asarray(b, float))
    return out


def solve_rf_miqp(rf, kap):
    """max mu + (kappa/T) sum v^2 y - kappa mu^2  s.t. leaf selection, big-M leaf boxes, one-hot, latency."""
    from pyscipopt import Model, quicksum
    a = np.r_[LO, np.zeros(D - 5)]; b = np.r_[HI, np.ones(D - 5)]; M = b - a
    m = Model(); m.hideOutput()
    u = [m.addVar(lb=float(a[j]), ub=float(b[j]), vtype="C" if j < 5 else "B") for j in range(D)]
    m.addCons(quicksum(u[5:IZ]) == 1); m.addCons(quicksum(u[IZ:]) == 1)          # one-hot (eq. 3)
    for k, s in enumerate(IMG):
        if LATENCY_MS[s] > LATENCY_LIMIT_MS:
            m.addCons(u[5 + k] == 0)                                             # latency (eq. 14)
    T = len(rf.estimators_); mu_terms, var_terms, boxes = [], [], []
    for est in rf.estimators_:
        leaves = leaf_boxes(est, a, b); yv = [m.addVar(vtype="B") for _ in leaves]
        m.addCons(quicksum(yv) == 1)                                             # leaf selection (eq. 12)
        for (L, U, v), y in zip(leaves, yv):
            for j in range(D):                                                   # big-M leaf box (eq. 13)
                if L[j] > a[j]:
                    m.addCons(u[j] >= L[j] - M[j] * (1 - y))
                if U[j] < b[j]:
                    m.addCons(u[j] <= U[j] + M[j] * (1 - y))
            mu_terms.append(v * y); var_terms.append(v * v * y)
        boxes.append((leaves, yv))
    mu = m.addVar(lb=-1e6, ub=1e6); m.addCons(mu == quicksum(mu_terms) / T)       # eq. 11
    obj = m.addVar(lb=-1e6, ub=1e6)
    m.addCons(obj <= mu + kap / T * quicksum(var_terms) - kap * mu * mu)         # concave objective (eq. 17)
    m.setObjective(obj, "maximize"); m.optimize()
    # PDF Part 7: the optimum is the intersection box of the selected leaves -> take its center
    Ls, Us = a.copy(), b.copy()
    for leaves, yv in boxes:
        L, U, _ = leaves[int(np.argmax([m.getVal(y) for y in yv]))]
        Ls, Us = np.maximum(Ls, L), np.minimum(Us, U)
    x = np.r_[(Ls[:5] + Us[:5]) / 2, [round(m.getVal(v)) for v in u[5:]]]
    return x, {"obj": float(m.getObjVal()), "status": m.getStatus(), "mu": float(m.getVal(mu))}


def optimize(P):
    """Shared initial design, then RF + MIQP rounds (PDF Algorithm 2). Returns the strategy log."""
    P.work.mkdir(parents=True, exist_ok=True)
    log_path = P.work / "rf_miqp_log.json"
    slog = json.loads(log_path.read_text()) if log_path.exists() else []
    print(f"phase 1: {P.n0} Latin-hypercube trials")
    hist = [train_and_evaluate(decode(u), 0, f"d0_{k:02d}", P) for k, u in enumerate(latin_hypercube(P.n0, seed=0))]
    for i in range(P.rounds):
        U = np.array([encode(r["cfg"]) for r in hist]); y = np.array([r["y"] for r in hist])
        print("\n========== RF DIAGNOSTICS ==========")
        print("Number of trials:", len(hist))
        print("Raw objective values:", y)
        print("All finite:", np.all(np.isfinite(y)))
        if len(y) > 0:
            print("Minimum objective:", np.min(y))
            print("Maximum objective:", np.max(y))
            print("Mean objective:", np.mean(y))
            print("Standard deviation:", np.std(y))
        print("\nIndividual trial results:")
        for index, result in enumerate(hist):
            print(
                f"Trial {index}: "
                f"tag={result.get('tag')} | "
                f"y={result.get('y')} | "
                f"mAP={result.get('mAP50_95')} | "
                f"MAE={result.get('mae_count')}"
            )
        ys = zscore(y)
        print("\nNormalized objectives:", ys)
        print("Normalized values finite:", np.all(np.isfinite(ys)))
        print("====================================\n")
        u, info = solve_rf_miqp(fit_rf(U, zscore(y)), kappa(i))
        r = train_and_evaluate(decode(u), 0, f"rf_miqp_r{i + 1}", P)
        if len(slog) <= i:
            slog.append({"round": i + 1, "cfg": decode(u), "info": info, "y": r["y"]})
            log_path.write_text(json.dumps(slog, indent=1))
        print(f"phase 2: round {i + 1}/{P.rounds}  y={r['y']:.4f}  best so far {max(e['y'] for e in slog[:i + 1]):.4f}"
              f"  (SCIP {info['status']})", flush=True)
        hist.append(r)
    return slog


# ============================================================================ final check + tuned model (PDF Part 9)
def final(P, from_study=None):
    """Re-train the best RF + MIQP configuration on new seeds, pick the best seed, test it once, export ONNX."""
    P.work.mkdir(parents=True, exist_ok=True)
    if from_study:                                      # reuse a finished study's final check (no retraining)
        d = json.loads(Path(from_study).read_text())["rf_miqp"]
        cfg, runs, source = d["cfg"], d["val"], f"study {from_study}"
    else:
        log_path = P.work / "rf_miqp_log.json"
        if not log_path.exists():
            raise SystemExit("run the optimize stage first (or pass --from-study)")
        db = json.loads((P.work / "trials.json").read_text())
        own = [db[cfg_key(e["cfg"], 0)] for e in json.loads(log_path.read_text())]
        cfg = max(own, key=lambda r: r["y"])["cfg"]
        print(f"final check: best RF + MIQP proposal {cfg}, seeds {list(P.seeds)}")
        runs, source = [train_and_evaluate(cfg, s, f"final_s{s}", P) for s in P.seeds], "optimize stage"
    ys = np.array([r["y"] for r in runs])
    se = float(ys.std(ddof=1) / np.sqrt(len(ys))) if len(ys) > 1 else 0.0
    best = max(runs, key=lambda r: r["y"])
    print(f"final check: y = {ys.mean():.4f} +/- {se:.4f} over {len(ys)} seed(s); best seed {best['seed']} "
          f"(y={best['y']:.4f}, conf {best['conf']})")

    pt = P.work / "tuned.pt"
    shutil.copy2(best["weights"], pt)                   # the tuned model, kept with this pipeline
    test = evaluate(pt, DATA, "test", cfg["imgsz"], P.eval_limit, P.device, conf=best["conf"])
    print(f"test (once): mAP50-95={test['mAP50_95']:.3f} MAE={test['mae_count']:.3f}")
    onnx = None
    try:
        from ultralytics import YOLO
        onnx = str(Path(YOLO(str(pt)).export(format="onnx", imgsz=cfg["imgsz"], device="cpu", verbose=False)))
    except Exception as exc:                            # ONNX is optional for the live stage
        print(f"ONNX export skipped: {exc}")
    tuned = {"cfg": cfg, "seed": best["seed"], "weights": str(pt), "onnx": onnx, "conf": best["conf"],
             "imgsz": cfg["imgsz"], "y_mean": float(ys.mean()), "y_se": se, "val": {k: best[k] for k in
             ("mAP50_95", "AP50", "precision", "recall", "mae_count", "y")}, "test": test, "source": source}
    (P.work / "tuned.json").write_text(json.dumps(tuned, indent=1))
    print(f"wrote {P.work / 'tuned.json'}")
    return tuned


# ============================================================================ SQL logging
def load_sql_config(path=None):
    """Returns (cfg, None) when usable, else (None, reason)."""
    cfg = dict(SQL)
    if path:
        cfg.update({k: v for k, v in json.loads(Path(path).read_text()).items() if not k.startswith("_")})
    if not cfg.get("enabled", True):
        return None, "disabled"
    cfg["password"] = os.environ.get(PASSWORD_ENV) or cfg.get("password")
    needed = ("host", "database") if cfg.get("trusted_connection") else ("host", "database", "username", "password")
    unfilled = [k for k in needed if isinstance(cfg.get(k), str) and cfg[k].startswith("<") and cfg[k].endswith(">")]
    if unfilled:
        return None, f"placeholders not filled in: {', '.join(unfilled)}" + \
               (f" (or set {PASSWORD_ENV})" if "password" in unfilled else "")
    return cfg, None


def odbc_driver(wanted):
    """The configured SQL Server ODBC driver if installed, else the newest one that is."""
    try:
        import pyodbc
        installed = pyodbc.drivers()
    except ImportError:
        return wanted
    for d in (wanted, "ODBC Driver 18 for SQL Server", "ODBC Driver 17 for SQL Server", "SQL Server"):
        if d in installed:
            return d
    return wanted


class SqlLogger:
    """One row per counted bottle, written in batches from a background thread so a slow or unreachable
    database never stalls counting. Rows that fail to write are kept and retried (oldest dropped past MAX)."""

    MAX_BUFFER = 100_000
    ERROR_EVERY_S = 30

    def __init__(self, cfg):
        from sqlalchemy import URL, Column, DateTime, Float, Integer, MetaData, String, Table, create_engine
        query, user, password = {}, cfg.get("username"), cfg.get("password")
        if cfg["dialect"].endswith("+pyodbc"):
            query["driver"] = odbc_driver(cfg.get("odbc_driver", "ODBC Driver 18 for SQL Server"))
            if query["driver"].startswith("ODBC Driver"):          # the built-in driver has no TLS options
                if cfg.get("encrypt"):
                    query["Encrypt"] = "yes"
                if cfg.get("trust_server_certificate"):
                    query["TrustServerCertificate"] = "yes"
            if cfg.get("trusted_connection"):
                query["Trusted_Connection"] = "yes"; user = password = None
        url = URL.create(cfg["dialect"], username=user, password=password,
                         host=cfg.get("host"), port=cfg.get("port"), database=cfg.get("database"), query=query)
        self.target = url.render_as_string(hide_password=True)
        # the built-in "SQL Server" ODBC driver rejects SQLAlchemy's typed string parameters (HY104)
        legacy = query.get("driver") == "SQL Server"
        self.engine = create_engine(url, pool_pre_ping=True, **({"use_setinputsizes": False} if legacy else {}))
        self.table = Table(cfg.get("table", "bottle_counts"), MetaData(),
                           Column("id", Integer, primary_key=True, autoincrement=True),
                           Column("ts_utc", DateTime, nullable=False),
                           Column("line_id", String(32)),
                           Column("track_id", Integer),          # ByteTrack id of the bottle
                           Column("direction", String(8)),       # in / out across the count line
                           Column("confidence", Float),          # detection score at the crossing
                           Column("model", String(128)))         # tuned weights that made the detection
        self.interval = cfg.get("flush_interval_s", 2)
        self.rows, self.lock, self.flush_lock = deque(), threading.Lock(), threading.Lock()
        self.ready, self.written, self.last_error = False, 0, 0.0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True); self.thread.start()

    def log(self, **row):
        row["ts_utc"] = datetime.now(timezone.utc).replace(tzinfo=None)
        with self.lock:
            self.rows.append(row)
            while len(self.rows) > self.MAX_BUFFER:
                self.rows.popleft()

    def _flush(self):
        from sqlalchemy.exc import SQLAlchemyError
        with self.flush_lock:
            batch = []
            try:
                if not self.ready:
                    self.table.metadata.create_all(self.engine)
                    self.ready = True
                    print(f"SQL connected: {self.target}, table {self.table.name}")
                with self.lock:
                    batch = list(self.rows); self.rows.clear()
                if batch:
                    with self.engine.begin() as conn:
                        conn.execute(self.table.insert(), batch)
                    self.written += len(batch)
            except SQLAlchemyError as exc:
                with self.lock:
                    self.rows.extendleft(reversed(batch))
                    while len(self.rows) > self.MAX_BUFFER:
                        self.rows.popleft()
                    kept = len(self.rows)
                if time.time() - self.last_error > self.ERROR_EVERY_S:
                    self.last_error = time.time()
                    print(f"SQL write failed (will retry, {kept} rows kept): {str(exc).splitlines()[0][:200]}")

    def _run(self):
        while not self.stop.wait(self.interval):
            self._flush()

    def close(self):
        self.stop.set(); self.thread.join(timeout=30); self._flush()
        print(f"SQL: {self.written} rows written, {len(self.rows)} not written")


def open_sql_logger(path=None):
    cfg, reason = load_sql_config(path)
    if cfg is None:
        print(f"SQL logging off: {reason}")
        return None
    return SqlLogger(cfg)


def resolve_device(requested):
    """Resolve and validate the Ultralytics device selector."""
    import torch

    if requested.lower() == "auto":
        if not torch.cuda.is_available():
            return "cpu"
        return "0"
    if requested.lower() == "cpu":
        return "cpu"

    if not torch.cuda.is_available():
        raise SystemExit(
            f"CUDA device '{requested}' was requested, but this PyTorch "
            "installation cannot access CUDA. Install a CUDA-enabled PyTorch "
            "build or pass --device cpu."
        )

    selector = requested.lower()
    if selector.startswith("cuda:"):
        selector = selector[len("cuda:"):]
    indices = selector.split(",")
    try:
        device_indices = [int(index) for index in indices]
    except ValueError as exc:
        raise SystemExit(
            "--device must be 'auto', 'cpu', a CUDA index (such as '0' or "
            "'cuda:0'), or a comma-separated list of CUDA indices."
        ) from exc
    if not device_indices or any(
        index < 0 or index >= torch.cuda.device_count()
        for index in device_indices
    ):
        raise SystemExit(
            f"CUDA device '{requested}' is not available; "
            f"this system reports {torch.cuda.device_count()} CUDA device(s)."
        )
    return ",".join(str(index) for index in device_indices)


# ============================================================================ Ignition (optional)
class IgnitionPoster:
    """Posts counts to the PDA_TRACK Web Dev 'count' endpoint from a background thread (deltas, so a missed
    post loses nothing): {"camera": <tag folder>, "count": <in view>, "delta": {"CountIn": n, "CountOut": m}}."""

    def __init__(self, url, camera, interval=1.0):
        self.url, self.camera, self.interval = url, camera, interval
        self.lock = threading.Lock()
        self.delta, self.in_view = {"CountIn": 0, "CountOut": 0}, 0
        threading.Thread(target=self._run, daemon=True).start()

    def add(self, direction):
        with self.lock:
            self.delta["CountIn" if direction == "in" else "CountOut"] += 1

    def _run(self):
        import requests
        while True:
            time.sleep(self.interval)
            with self.lock:
                delta = dict(self.delta); self.delta = {"CountIn": 0, "CountOut": 0}
                payload = {"camera": self.camera, "count": self.in_view, "delta": delta}
            try:
                requests.post(self.url, json=payload, timeout=3).raise_for_status()
            except requests.RequestException as exc:
                print(f"Ignition POST failed (will retry, counts kept): {exc}")
                with self.lock:
                    for k, v in delta.items():
                        self.delta[k] += v


class Publisher:
    """Pushes annotated BGR frames to MediaMTX through ffmpeg (e.g. rtsp://localhost:8554/cam1_det), so the
    Ignition Inline Frame can show the detections at http://<host>:8888/cam1_det/."""

    def __init__(self, url, width, height, fps, ffmpeg="ffmpeg"):
        cmd = [ffmpeg, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-framerate", str(fps), "-use_wallclock_as_timestamps", "1", "-i", "-",
               "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-profile:v", "baseline",
               "-pix_fmt", "yuv420p", "-g", str(max(fps * 2, 2)), "-f", "rtsp", "-rtsp_transport", "tcp", url]
        self.size = (width, height)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def alive(self):
        return self.proc.poll() is None

    def write(self, frame):
        try:
            self.proc.stdin.write(frame.tobytes())
        except (BrokenPipeError, OSError):
            pass

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        self.proc.terminate()


# ============================================================================ live counting with the tuned model
class LineCounter:
    """Counts each track once when its centre crosses the line A -> B (normalised 0..1 points).
    Negative side -> positive side of A->B is "in", the opposite is "out"."""

    def __init__(self, a, b):
        (self.ax, self.ay), (bx, by) = a, b
        self.dx, self.dy = bx - self.ax, by - self.ay
        self.length_sq = self.dx ** 2 + self.dy ** 2
        if self.length_sq == 0:
            raise ValueError("line endpoints must differ")
        self.last, self.counted, self.frame = {}, set(), 0

    def _side(self, p):
        return self.dx * (p[1] - self.ay) - self.dy * (p[0] - self.ax)

    def update(self, tid, p):
        prev = self.last.get(tid); self.last[tid] = (p, self.frame)
        if prev is None or tid in self.counted:
            return None
        s0, s1 = self._side(prev[0]), self._side(p)
        if (s0 < 0) == (s1 < 0):
            return None
        w = s0 / (s0 - s1)                                  # where the motion meets the line: on segment A-B?
        ix, iy = prev[0][0] + w * (p[0] - prev[0][0]), prev[0][1] + w * (p[1] - prev[0][1])
        t = ((ix - self.ax) * self.dx + (iy - self.ay) * self.dy) / self.length_sq
        if not 0.0 <= t <= 1.0:
            return None
        self.counted.add(tid)
        return "in" if s0 < 0 else "out"

    def end_frame(self):
        self.frame += 1
        if self.frame % 300 == 0:                            # forget tracks unseen for 150 frames
            for tid in [t for t, (_, seen) in self.last.items() if seen < self.frame - 150]:
                del self.last[tid]; self.counted.discard(tid)


def run(P, args):
    import cv2
    from ultralytics import YOLO
    tuned_path = Path(args.tuned) if args.tuned else P.work / "tuned.json"
    if not tuned_path.exists():
        raise SystemExit(f"{tuned_path} not found: run the final stage first")
    tuned = json.loads(tuned_path.read_text())
    weights = tuned["onnx"] if args.onnx and tuned.get("onnx") else tuned["weights"]
    if not Path(weights).exists():                  # copied to another computer: look next to tuned.json
        weights = str(tuned_path.parent / Path(weights).name)
    model = YOLO(weights, task="detect")
    imgsz, conf = tuned["imgsz"], tuned["conf"]
    model_name = f"rf_miqp_seed{tuned['seed']}/{Path(weights).name}"
    line = [[float(v) for v in args.line.split(",")[:2]], [float(v) for v in args.line.split(",")[2:]]]
    counter, totals = LineCounter(*line), {"in": 0, "out": 0}
    sql = open_sql_logger(args.sql_config)
    poster = IgnitionPoster(args.ignition_url, args.ignition_camera) if args.ignition_url else None
    src = int(args.source) if args.source.isdigit() else args.source
    is_file = isinstance(src, str) and Path(src).exists()
    cap = cv2.VideoCapture(src)
    pub, next_pub_try = None, 0.0
    print(f"live: {args.source} | {model_name} imgsz {imgsz} conf {conf} | tuned {tuned['cfg']}"
          + (f" | publishing {args.publish}" if args.publish else ""))
    frames, t_last, n_last = 0, time.time(), 0
    try:
        while args.max_frames == 0 or frames < args.max_frames:
            ok, frame = cap.read()
            if not ok:
                if is_file:
                    break
                print("stream lost, reconnecting in 2 s"); time.sleep(2); cap.release(); cap = cv2.VideoCapture(src)
                continue
            h, w = frame.shape[:2]
            r = model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=imgsz, conf=conf,
                            device=P.device, verbose=False)[0]
            b = r.boxes
            if b.id is not None:
                for (x1, y1, x2, y2), tid, c in zip(b.xyxy.cpu().numpy(), b.id.int().cpu().numpy(), b.conf.cpu().numpy()):
                    direction = counter.update(int(tid), ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h))
                    if direction:
                        totals[direction] += 1
                        if sql:
                            sql.log(line_id=args.line_id, track_id=int(tid), direction=direction,
                                    confidence=float(c), model=model_name)
                        if poster:
                            poster.add(direction)
            counter.end_frame()
            if poster:
                poster.in_view = len(b)
            frames += 1
            if args.show or args.publish:
                img = r.plot()
                p = [(int(x * w), int(y * h)) for x, y in line]
                cv2.line(img, p[0], p[1], (0, 255, 255), 2)
                cv2.putText(img, f"in {totals['in']}  out {totals['out']}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2, cv2.LINE_AA)
                if args.publish:
                    scale = min(1.0, args.publish_width / w)
                    ow, oh = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2       # yuv420p needs even sides
                    if pub is not None and not pub.alive():
                        pub.close(); pub = None
                    if pub is None and time.time() >= next_pub_try:     # (re)start, e.g. after MediaMTX restarts
                        next_pub_try = time.time() + 5
                        fps = int(cap.get(cv2.CAP_PROP_FPS) or 0) or 15
                        pub = Publisher(args.publish, ow, oh, min(fps, 30), args.ffmpeg)
                    if pub is not None:
                        pub.write(cv2.resize(img, (ow, oh)) if (ow, oh) != (w, h) else img)
                if args.show:
                    cv2.imshow("RF + MIQP YOLO26n", img)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            if time.time() - t_last > 5:
                print(f"in view {len(b)}  in {totals['in']}  out {totals['out']}  "
                      f"{(frames - n_last) / (time.time() - t_last):.1f} fps")
                t_last, n_last = time.time(), frames
    finally:
        cap.release()
        if pub is not None:
            pub.close()
        if args.show:
            cv2.destroyAllWindows()
        if sql:
            sql.close()
    print(f"live done: {frames} frames, in {totals['in']}, out {totals['out']}")
    return totals


# ============================================================================ command line
def prompt_stage():
    """Choose a pipeline stage when the script is launched without arguments."""
    stages = ("optimize", "final", "run", "all")
    print("\nRF + MIQP YOLO26n pipeline")
    for index, stage in enumerate(stages, start=1):
        print(f"  {index}. {stage}")
    while True:
        try:
            choice = input("Select a stage [1-4]: ").strip().lower()
        except EOFError as exc:
            raise SystemExit(
                "No command-line stage was supplied and interactive input is "
                "unavailable. Run this file in a terminal or pass a stage."
            ) from exc
        if choice in stages:
            return choice
        if choice in ("1", "2", "3", "4"):
            return stages[int(choice) - 1]
        print("Enter 1-4 or a stage name (optimize, final, run, all).")


def prompt_source(required):
    """Ask for a camera index, video path, or stream URL."""
    while True:
        try:
            source = input(
                "Video source (camera index, file path, or stream URL): "
            ).strip()
        except EOFError as exc:
            raise SystemExit(
                "A video source is required. Run this file in a terminal or "
                "pass --source."
            ) from exc
        if source or not required:
            return source
        print("A source is required for the run stage.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", nargs="?", choices=["optimize", "final", "run", "all"],
                    help="pipeline stage (omit to choose from an interactive menu)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 epoch, 3 + 2 trials, 1 seed, 10%% of data")
    ap.add_argument("--work", help=f"output folder (default {WORK.name}/, quick mode {WORK.name}_quick/)")
    ap.add_argument("--device", default="auto",
                    help="YOLO device: auto (CUDA when available), cpu, or CUDA index such as 0 (default: auto)")
    ap.add_argument("--from-study", help="final stage: reuse a finished study's final.json instead of retraining")
    ap.add_argument("--tuned", help="run stage: tuned.json to use (default <work>/tuned.json)")
    ap.add_argument("--source", help="run stage: video file, rtsp:// URL or camera index")
    ap.add_argument("--show", action="store_true", help="run stage: show the annotated video")
    ap.add_argument("--onnx", action="store_true", help="run stage: use the ONNX export")
    ap.add_argument("--max-frames", type=int, default=0, help="run stage: stop after this many frames (0 = no limit)")
    ap.add_argument("--line", default="0.5,0.0,0.5,1.0", help="count line x1,y1,x2,y2 in 0..1 (default vertical, centre)")
    ap.add_argument("--line-id", default="line1", help="line name stored in each SQL row")
    ap.add_argument("--sql-config", help="JSON with the SQL keys (overrides the SQL block in this file)")
    ap.add_argument("--ignition-url", help="e.g. http://localhost:8088/system/webdev/PDA_TRACK/count")
    ap.add_argument("--ignition-camera", default="cam1", help="Cameras/<name> tag folder to post to")
    ap.add_argument("--publish", help="run stage: push the annotated video to this RTSP URL, e.g. "
                                      "rtsp://localhost:8554/cam1_det")
    ap.add_argument("--publish-width", type=int, default=960, help="max width of the published video")
    ap.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable for --publish")
    args = ap.parse_args(argv)
    if args.stage is None:
        args.stage = prompt_stage()
    if args.stage == "run" and not args.source:
        args.source = prompt_source(required=True)
    elif args.stage == "all" and not args.source:
        print("The all stage can run live counting after optimization and training.")
        args.source = prompt_source(required=False)


    device = resolve_device(args.device)
    if device == "cpu":
        print("YOLO device: CPU")
    else:
        import torch
        indices = [int(index) for index in device.split(",")]
        print("YOLO CUDA device(s): " + ", ".join(
            f"{index} ({torch.cuda.get_device_name(index)})"
            for index in indices
        ))

    P = Params(device=device, n0=3, rounds=2, seeds=(1,), epochs=1000, fraction=0.1, eval_limit=30,
               work=WORK.with_name(WORK.name + "_quick")) if args.quick else Params(device=device)
    if args.work:
        P.work = Path(args.work)
    P.work.mkdir(parents=True, exist_ok=True)

    if args.stage in ("optimize", "all"):
        optimize(P)
    if args.stage in ("final", "all"):
        final(P, args.from_study)
    if args.stage == "run" or (args.stage == "all" and args.source):
        if not args.source:
            raise SystemExit("--source is required for the run stage")
        run(P, args)


if __name__ == "__main__":
    main()
