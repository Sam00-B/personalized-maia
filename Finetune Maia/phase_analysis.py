"""
Personalization gain by game phase.

Reads the per-position results written by finetune_maia2.py (openings experiment) and reports, for each phase
of the game and each training size, how much the fine-tuned models improve on the original Maia-2:

    Top-1 and Top-3 change (points), NLL change (negative = better),
    with 95% intervals that resample whole games (paired: same positions, seeds averaged).

Phases (computed from each position's FEN; ply = half-moves played so far):
    opening (plies 0-9)    the moves that were excluded in the first experiments
    opening (plies 10-19)
    middlegame             ply >= 20 and non-pawn material above the endgame threshold
    endgame                ply >= 20 and non-pawn material <= threshold  (default 26 points, N=B=3, R=5, Q=9, both sides)

Run from the `Finetune Maia` folder after the openings runs have finished:
    python phase_analysis.py
    python phase_analysis.py --results_dir finetune_results_open --control "_fx4_control_Optemm"
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results_dir", default="finetune_results_open")
ap.add_argument("--lr", default="2e-05", help="learning rate as it appears in the file names")
ap.add_argument("--own_suffix", default="", help="file-name suffix of the guilleo-trained runs (after '_fbn_nodo')")
ap.add_argument("--control", default=None, help="file-name suffix of control runs, e.g. _fx4_control_Optemm (optional)")
ap.add_argument("--sizes", type=int, nargs="+", default=[10, 25, 50, 100, 200])
ap.add_argument("--endgame_material", type=int, default=26)
ap.add_argument("--n_boot", type=int, default=5000)
args = ap.parse_args()

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, args.results_dir)
VAL = {"n": 3, "b": 3, "r": 5, "q": 9}
PHASES = ["opening (plies 0-9)", "opening (plies 10-19)", "middlegame", "endgame"]
COLORS = dict(zip(PHASES, ["tab:red", "tab:orange", "tab:blue", "tab:green"]))
METRICS = [("top1_hit", "Top-1 change (points)", 100), ("top3_hit", "Top-3 change (points)", 100),
           ("nll", "NLL change (negative = better)", 1)]


def phase_of(fen):
    parts = fen.split(" ")
    ply = (int(parts[5]) - 1) * 2 + (1 if parts[1] == "b" else 0)
    if ply < 10:
        return PHASES[0]
    if ply < 20:
        return PHASES[1]
    material = sum(VAL[ch.lower()] for ch in parts[0] if ch.lower() in VAL)
    return PHASES[3] if material <= args.endgame_material else PHASES[2]


base = pd.read_csv(os.path.join(RES, "test_preds_n0_s0.csv"))
phase = base["fen"].map(phase_of).to_numpy()
rng = np.random.default_rng(0)
zero = {c: base[c].astype(float).to_numpy() for c, _, _ in METRICS}


def load(n, suffix):
    files = sorted(glob.glob(os.path.join(RES, f"test_preds_n{n}_s*_lr{args.lr}_fbn_nodo{suffix}.csv")))
    if not files:
        return None
    dfs = [pd.read_csv(f) for f in files]
    for d in dfs:
        assert (d["fen"].values == base["fen"].values).all(), "result files are not aligned"
    return {c: np.mean([d[c].astype(float).to_numpy() for d in dfs], axis=0) for c, _, _ in METRICS}, len(files)


def boot(values, mask):
    """mean and 95% CI (resampling games) of `values` over the positions selected by `mask`."""
    v = values[mask]
    codes, _ = pd.factorize(base["game_id"].to_numpy()[mask])
    G = codes.max() + 1
    counts = np.bincount(codes, minlength=G).astype(float)
    sums = np.bincount(codes, weights=v, minlength=G)
    idx = rng.integers(0, G, size=(args.n_boot, G))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return v.mean(), lo, hi


# ---------------------------------------------------------------- zero-shot baseline by phase
print("=== Zero-shot Maia-2 on the openings test set, by phase ===")
rows0 = []
for ph in PHASES:
    m = phase == ph
    rows0.append({"phase": ph, "positions": int(m.sum()), "games": base["game_id"][m].nunique(),
                  "Top-1 (%)": round(zero["top1_hit"][m].mean() * 100, 2),
                  "Top-3 (%)": round(zero["top3_hit"][m].mean() * 100, 2), "NLL": round(zero["nll"][m].mean(), 3)})
print(pd.DataFrame(rows0).to_string(index=False))

# ---------------------------------------------------------------- change vs zero-shot, by phase and size
results = []   # long table for the CSV
curve = {}     # (kind, phase, metric) -> list of (size, mean, lo, hi)
kinds = [("own", args.own_suffix)] + ([("control", args.control)] if args.control else [])
print("\n=== Change vs zero-shot (paired, seeds averaged; 95% CI resampling games) ===")
print("Top-1 / Top-3 in points (positive = better); NLL: negative = better\n")
for n in args.sizes:
    loaded = {k: load(n, suf) for k, suf in kinds}
    if loaded["own"] is None:
        print(f"{n} games: no result files found, skipped")
        continue
    print(f"--- {n} training games ---")
    for ph in PHASES:
        m = phase == ph
        print(f"{ph}  ({int(m.sum())} positions)")
        for kind, _ in kinds:
            if loaded[kind] is None:
                continue
            arrs, nseeds = loaded[kind]
            parts = []
            for c, lab, sc in METRICS:
                mean, lo, hi = boot(arrs[c] - zero[c], m)
                results.append({"size": n, "phase": ph, "model": kind, "metric": c, "change": mean * sc,
                                "lo": lo * sc, "hi": hi * sc})
                curve.setdefault((kind, ph, c), []).append((n, mean * sc, lo * sc, hi * sc))
                parts.append(f"{c.replace('_hit', '')} {mean * sc:+.3f} [{lo * sc:+.3f}, {hi * sc:+.3f}]")
            print(f"    {kind:8s}" + " | ".join(parts))
    print()

os.makedirs(RES, exist_ok=True)
pd.DataFrame(results).to_csv(os.path.join(RES, "phase_analysis.csv"), index=False)

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, (c, lab, _) in zip(axes, METRICS):
    ax.axhline(0, color="gray", ls="--")
    for ph in PHASES:
        for kind, _ in kinds:
            pts = curve.get((kind, ph, c))
            if not pts:
                continue
            x = np.array([p[0] for p in pts], float) * (1.0 if kind == "own" else 1.04)
            y, lo, hi = (np.array([p[k] for p in pts]) for k in (1, 2, 3))
            ax.errorbar(x, y, yerr=[y - lo, hi - y], marker="o", ms=4, capsize=2, lw=1.4 if kind == "own" else 1.0,
                        ls="-" if kind == "own" else "--", color=COLORS[ph],
                        label=f"{ph}" + ("" if kind == "own" else " (control)"))
    ax.set_xscale("log")
    sizes_shown = sorted({p[0] for pts in curve.values() for p in pts})
    ax.set_xticks(sizes_shown); ax.set_xticklabels([str(s) for s in sizes_shown])
    ax.minorticks_off()
    ax.set_xlabel("training games"); ax.set_ylabel(lab); ax.grid(alpha=0.3)
axes[0].legend(fontsize=7)
fig.suptitle("Change vs. zero-shot Maia-2 on guilleo's test games, by phase of the game (solid = trained on guilleo"
             + (", dashed = control" if args.control else "") + ")")
fig.tight_layout()
out = os.path.join(RES, "phase_analysis.png")
fig.savefig(out, dpi=200)
print("saved", out, "and phase_analysis.csv")