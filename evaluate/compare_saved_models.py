"""
Re-create the model comparison from SAVED model files (no training).

Evaluates, on the held-out test positions (test set/test_elo.csv):
    * the original pretrained Maia-2 (always included, used as the zero-shot reference)
    * every saved fine-tuned model (.pt files written by finetune_maia2.py --save_model)

and prints, for each model, Top-1 / Top-3 / NLL with 95% bootstrap intervals (resampling whole games),
then paired differences (same positions) between every pair of models, e.g.
    guilleo-trained minus original, control minus original, guilleo-trained minus control.

Run it from the `Finetune Maia` folder (or anywhere; it searches the parent folders for the data and models):

    python compare_saved_models.py

Default models (change with --model):
    guilleo-trained : finetune_results/models/guilleo_200games_s0_lr2e-05_fbn_nodo.pt
    control (Optemm): finetune_results/models/Optemm_200games_s0_lr2e-05_fbn_nodo_fx4.pt

Your own list, any number of models:
    python compare_saved_models.py --model "own 100 games=finetune_results/models/guilleo_100games_s0_lr2e-05_fbn_nodo.pt" \
                                   --model "control 100 games=finetune_results/models/Optemm_100games_s0_lr2e-05_fbn_nodo_fx4.pt"

Outputs (in finetune_results/): saved_model_summary.csv, saved_model_paired.csv, saved_model_test_preds.csv
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from maia2 import model as maia_model
from maia2.inference import preprocessing
from maia2.utils import create_elo_dict, get_all_possible_moves, mirror_move

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=None, help="folder that contains 'test set' (the data folder)")
ap.add_argument("--models_dir", default=None, help="folder that contains the saved .pt files")
ap.add_argument("--model", action="append", default=[], help='"label=path/to/model.pt" (repeatable)')
ap.add_argument("--n_boot", type=int, default=5000)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()


def first_existing(cands):
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


# ---------------------------------------------------------------- locate data and models
test_csv = first_existing([os.path.join(r, "test set", "test_elo.csv")
                           for r in (args.root, HERE, PARENT, os.path.dirname(PARENT)) if r])
if test_csv is None:
    raise SystemExit("Could not find 'test set/test_elo.csv'. Pass --root <your data folder>.")
models_dir = first_existing([args.models_dir,
                             os.path.join(HERE, "finetune_results", "models"),
                             os.path.join(HERE, "Finetune Maia", "finetune_results", "models"),
                             os.path.join(PARENT, "Finetune Maia", "finetune_results", "models"),
                             os.path.join(os.path.dirname(test_csv), "..", "Finetune Maia", "finetune_results", "models")])
if models_dir is None and not args.model:
    raise SystemExit("Could not find finetune_results/models. Pass --models_dir or --model label=path.")
out_dir = os.path.dirname(models_dir) if models_dir else HERE
print("test file :", test_csv)
print("models dir:", models_dir)

if args.model:
    specs = []
    for s in args.model:
        label, _, path = s.partition("=")
        specs.append((label.strip(), path.strip()))
else:
    specs = [("guilleo-trained (200 games)", os.path.join(models_dir, "guilleo_200games_s0_lr2e-05_fbn_nodo.pt")),
             ("control, Optemm-trained (200 games, 4 epochs)",
              os.path.join(models_dir, "Optemm_200games_s0_lr2e-05_fbn_nodo_fx4.pt"))]

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device    :", device)

# ---------------------------------------------------------------- data -> tensors
all_moves = get_all_possible_moves()
all_moves_dict = {m: i for i, m in enumerate(all_moves)}
elo_dict = create_elo_dict()

df = pd.read_csv(test_csv).dropna(subset=["fen", "move", "elo_self", "elo_oppo"]).reset_index(drop=True)
boards, e_self, e_oppo, legal, target, keep = [], [], [], [], [], []
for i, (fen, move, es, eo) in enumerate(zip(df["fen"], df["move"], df["elo_self"], df["elo_oppo"])):
    b, s_cat, o_cat, lm = preprocessing(fen, int(es), int(eo), elo_dict, all_moves_dict)
    mv = mirror_move(move) if fen.split(" ")[1] == "b" else move      # Maia-2 sees Black positions mirrored
    idx = all_moves_dict.get(mv)
    if idx is None or lm[idx] == 0:
        continue
    boards.append(b); e_self.append(s_cat); e_oppo.append(o_cat); legal.append(lm); target.append(idx); keep.append(i)
ds = TensorDataset(torch.stack(boards), torch.tensor(e_self), torch.tensor(e_oppo),
                   torch.stack(legal), torch.tensor(target))
meta = df.iloc[keep][["game_id", "fen", "move"]].reset_index(drop=True)
print(f"test positions: {len(ds)} from {meta['game_id'].nunique()} games\n")


@torch.no_grad()
def evaluate(model, batch_size=256):
    model.eval()
    t1, t3, nll = [], [], []
    for b, es, eo, lg, tg in DataLoader(ds, batch_size=batch_size, shuffle=False):
        b, es, eo, lg, tg = b.to(device), es.to(device), eo.to(device), lg.to(device), tg.to(device)
        logits, _, _ = model(b, es, eo)
        logits = logits.masked_fill(lg == 0, float("-inf"))
        logp = F.log_softmax(logits, dim=-1)
        nll.append(-logp.gather(1, tg[:, None]).squeeze(1))
        top = logits.topk(3, dim=-1).indices
        t1.append(top[:, 0] == tg)
        t3.append((top == tg[:, None]).any(dim=1))
    return (torch.cat(t1).cpu().numpy().astype(float), torch.cat(t3).cpu().numpy().astype(float),
            torch.cat(nll).cpu().numpy())


def load(path=None):
    m = maia_model.from_pretrained(type="rapid", device=device)
    if path:
        m.load_state_dict(torch.load(path, map_location=device))
    m.eval()
    return m


# ---------------------------------------------------------------- evaluate every model
results = {}
print("Evaluating original Maia-2 ...")
results["original (zero-shot)"] = evaluate(load())
for label, path in specs:
    if not os.path.isfile(path):
        print(f"WARNING: skipping '{label}': file not found: {path}")
        continue
    print(f"Evaluating {label} ...")
    results[label] = evaluate(load(path))

names = list(results)
orig = results[names[0]]
for n in names[1:]:
    if np.allclose(results[n][2], orig[2], atol=1e-6):
        print(f"\nNOTE: '{n}' gives exactly the same predictions as the original model. It was probably saved after "
              f"early stopping reverted to the pretrained weights, so it contains no training. "
              f"(For a real control model, train with --fixed_epochs 4 --save_model.)")

# ---------------------------------------------------------------- game-level bootstrap
codes, uniques = pd.factorize(meta["game_id"])
G = len(uniques)
counts = np.bincount(codes, minlength=G).astype(float)
rng = np.random.default_rng(args.seed)
idx = rng.integers(0, G, size=(args.n_boot, G))


def boot_ci(values):
    sums = np.bincount(codes, weights=values, minlength=G)
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return np.percentile(means, [2.5, 97.5])


METRICS = [("Top-1 (%)", 0, 100), ("Top-3 (%)", 1, 100), ("NLL", 2, 1)]

summary = []
print("\n=== Each model on the test positions (95% CI resampling games) ===")
for n in names:
    row = {"model": n}
    parts = []
    for label, k, sc in METRICS:
        v = results[n][k]
        lo, hi = boot_ci(v)
        row[label] = v.mean() * sc; row[label + " lo"] = lo * sc; row[label + " hi"] = hi * sc
        parts.append(f"{label} {v.mean() * sc:.2f} ({lo * sc:.2f} to {hi * sc:.2f})")
    summary.append(row)
    print(f"{n:48s} " + " | ".join(parts))

paired = []
print("\n=== Paired differences on identical positions (A minus B, 95% CI resampling games) ===")
print("Top-1 and Top-3 in points (positive = A better); NLL lower is better (negative = A better)\n")
pairs = [(n, names[0]) for n in names[1:]] + [(a, b) for a, b in itertools.combinations(names[1:], 2)]
for a, b in pairs:
    row = {"A": a, "B": b}
    parts = []
    for label, k, sc in METRICS:
        d = results[a][k] - results[b][k]
        lo, hi = boot_ci(d)
        row[label] = d.mean() * sc; row[label + " lo"] = lo * sc; row[label + " hi"] = hi * sc
        parts.append(f"{label.split(' ')[0]} {d.mean() * sc:+.3f} [{lo * sc:+.3f}, {hi * sc:+.3f}]")
    paired.append(row)
    print(f"{a}  minus  {b}")
    print("    " + " | ".join(parts))

# ---------------------------------------------------------------- save
os.makedirs(out_dir, exist_ok=True)
pd.DataFrame(summary).to_csv(os.path.join(out_dir, "saved_model_summary.csv"), index=False)
pd.DataFrame(paired).to_csv(os.path.join(out_dir, "saved_model_paired.csv"), index=False)
preds = meta.copy()
for n in names:
    preds[f"{n} | top1"], preds[f"{n} | top3"], preds[f"{n} | nll"] = results[n]
preds.to_csv(os.path.join(out_dir, "saved_model_test_preds.csv"), index=False)
print(f"\nSaved saved_model_summary.csv, saved_model_paired.csv and saved_model_test_preds.csv in {out_dir}")