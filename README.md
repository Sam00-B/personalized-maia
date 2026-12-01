# Personalized Maia: Few-Shot Alignment to Individual Chess Players

Course project for CSC 457 (Data Analysis, Decision-Making and Data Visualization), University of South Dakota, Fall 2026.

**Question.** Maia models predict the move a typical player of a given rating would make. Can fine-tuning Maia-2 on a small number of games from one player make it predict that player's moves better, how many games does it take, and in which phase of the game does the gain appear?

## Summary of results

**Setup.** One public Lichess rapid player (Player 1, about 1600), 399 games, split chronologically by game. Test = newest 60 games, never used for training or model selection. Metrics: Top-1, Top-3 and NLL (negative log-likelihood of the played move), with 95% bootstrap intervals that resample games.

Two versions of the data were used, with the same games in every split:

| Version | Positions | Test positions | Notes |
|---|---|---|---|
| Without opening | 11,446 | 1,744 | First 10 plies excluded |
| With opening | all moves from ply 0 | 2,044 (300 opening positions) | Validation set grows from 1,158 to 1,358 |

### Without the first 10 plies (original experiments)

| Model | Top-1 (%) | Top-3 (%) | NLL |
|---|---|---|---|
| Maia-1500 (lc0), zero-shot | 50.34 | 79.30 | n/a |
| Maia-2 rapid, zero-shot | 51.43 | 80.50 | 1.443 |
| Maia-2 fine-tuned on 100 games of the player (3-seed mean) | 52.66 | 81.35 | 1.413 |
| Maia-2 fine-tuned on 200 games of the player (3-seed mean) | 52.66 | 81.80 | 1.402 |

- NLL improves steadily with more games (about -0.011 at 25 games to -0.040 at 200 games; paired intervals exclude zero from 25 games on). Top-1 and Top-3 gains are small (about 1 point) and less consistent.
- Fine-tuning needed BatchNorm statistics frozen and dropout disabled; without that, no gain appeared.

### With the first 10 plies (opening experiment)

| Model | Top-1 (%) | Top-3 (%) | NLL |
|---|---|---|---|
| Maia-2 rapid, zero-shot | about 50.0 | about 78.4 | about 1.51 |
| Maia-2 fine-tuned on 200 games of the player | 55.9 | 83.0 | 1.31 |

### Results by phase of the game

Each test position is assigned a phase from its FEN: opening (plies 0-9), opening (plies 10-19), middlegame, endgame (after ply 20, combined non-pawn material of both sides of 26 points or less; N/B = 3, R = 5, Q = 9). Changes are paired versus zero-shot Maia-2, with 95% bootstrap intervals over games.

- **The original model is weakest in the opening.** Zero-shot, plies 0-9: Top-1 42.0%, NLL 1.916. Endgame: Top-1 56.7%, NLL 1.240.
- **Very large gain in plies 0-9.** Fine-tuning raised Top-1 by about +32.7 points (42% to about 74%), Top-3 by about +26.7 points, and lowered NLL by about 1.11. Even 25 games gave almost the full effect (Top-1 +31.8 points).
- **Plies 10-19 also improve.** Top-3 +5 to +7 points, NLL from -0.051 (25 games) to -0.167 (200 games). Top-1 does not change reliably.
- **No reliable gain in the middlegame and endgame.** NLL stays near zero. The middlegame Top-1 gain (about +1.7 points) is borderline and significant only at 50 and 100 games; about 48 intervals were examined, so a few borderline results can occur by chance.

### Control experiment (training on a different player)

Control player (Player 2): 400 recent rapid games downloaded, 395 games and 12,163 positions after filtering, rated 1470-1610 (average 1527), played 2026-07-12 to 2026-11-08. No game overlaps with Player 1. Maia-2 was fine-tuned on Player 2's games with identical settings and tested on Player 1's test games, under two protocols: early stopping on Player 1's validation set, and a fixed 4 epochs with no selection.

- **Early stopping:** the control barely improved at 10-50 games (NLL change -0.002 to -0.004). At 100 and 200 games it reverted to the pretrained model, because validation got worse right away.
- **Own games vs control (NLL difference, own minus control):** -0.023 at 50 games, -0.030 at 100, -0.040 at 200; intervals exclude zero.
- **Fixed epochs:** the control gets worse (NLL +0.019, +0.046, +0.103 at 50, 100, 200 games), so the difference is -0.044, -0.076 and -0.136. Top-1 is higher for Player 1's own games by 2.47 points at 200 games (interval +1.01 to +4.07).
- **Opening (plies 0-9):** early-stopped control gave no Top-1 gain (-3.3 points at 100 games) and only a small Top-3 and NLL gain (+6.0 points, -0.097). With fixed 4 epochs the control NLL got worse (+0.38 at 100 games). At 100 games the Top-1 gap between own and control is about 36 points.

**Interpretation.** Most of the personalization gain is concentrated in the opening, where players repeat their choices, and it is mostly specific to Player 1. In the middlegame and endgame, positions rarely repeat and a few hundred games are not enough for plain fine-tuning.

### Limitations

- One main player and one control player. The control player is rated about 60 points lower and played in a different period, so the control supports but does not prove player-specific personalization.
- Only 60 test games: 300 opening positions and 418 endgame positions (from 30 games), so some intervals are wide.
- Many opening positions repeat across games, so opening gains are easier to get. Seen and new opening positions have not yet been separated.
- Phase boundaries (ply 20, 26 points of material) are our own choice, and many intervals were examined, so a few borderline results may be chance.
- The early-stopped control at 200 games reverted to the pretrained model, and one comparison used a different protocol (fixed epochs) than Player 1's models.
- Settings were chosen on validation, but test results of several settings were visible during development.

### Next steps

- Split opening test positions into those seen in training and those not, to measure how much of the gain is memory of the repertoire.
- Lighter personalization (staying close to pretrained weights, small adapters) to try to improve the middlegame and endgame.
- More players, averaged learning curves, and Maia-3 as the base model.
- Visualizations of positions the personalized model fixes or breaks, and the final report.

## Repository layout

Scripts use paths relative to their own folder and its parent, so keep this layout (the heavy folders are not in the repo, see `.gitignore`):

```
personalized-maia/             <- repository root
  prepare_dataset.py           decompress and filter the Maia 1500-Elo test set
  collect_player_games.py      download a player's games from the Lichess API, build positions
  collect_control_player.py    same for the control player, builds nested training sets
  split_games.py               chronological split by game: test / validation / training sets
  add_elo.py                   add own and opponent rating columns
  build_opening_datasets.py    rebuild the same splits including the first 10 plies; writes to openings/
  test_maia.py                 smoke test: loads Maia-2 and predicts the first move from the start position
  requirements.txt
  .gitignore
  Finetune Maia/
    finetune_maia2.py          fine-tune Maia-2 and evaluate (options: --n_games, --seed, --lr,
                               --freeze_bn, --no_dropout, --fixed_epochs, --train_dir, --tag, --save_model,
                               --data_root, --out_dir)
    compare_runs.py            paired comparison of two runs
    compare_control.py         own games vs control player
    plot_learning_curve.py     learning-curve figures and tables
    phase_analysis.py          gain over zero-shot by phase of the game (opening 0-9, opening 10-19, middlegame, endgame)
    finetune_results/          predictions and figures, first 10 plies excluded
    finetune_results_open/     predictions and figures, first 10 plies included
  analyze/
    analyze_one_game.py        compare original / trained models move by move on one test game
  evaluate/
    evaluate_maia.py             Maia-1500 (lc0) on the general test set
    evaluate_maia_single_game.py Maia-1500 (lc0) on one game
    evaluate_maia2.py            zero-shot Maia-2 baseline
    compare_saved_models.py      re-evaluate saved .pt models (own vs control vs original) with paired bootstrap
  player baseline/
    evaluate_player_baseline.py  Maia-1500 / 1600 (lc0) baselines on the player's test games
```

## Setup

Python 3.12 and a virtual environment: `python -m venv .venv`, then activate it.
`python -m pip install -r requirements.txt` (install a CUDA build of PyTorch if you have an NVIDIA GPU).
For the lc0 baselines only: download Leela Chess Zero (v0.32.1, CPU build) and the Maia-1500 / Maia-1600 weights from the Maia Chess repository. Maia-2 weights download automatically on first use.

## Reproducing the experiments

```
python collect_player_games.py                 # set USERNAME inside the script first
python split_games.py
python add_elo.py
python collect_control_player.py               # set USERNAME to the control player
python test_maia.py                            # optional: check that Maia-2 loads and runs

cd "Finetune Maia"
python finetune_maia2.py --n_games 0                                   # zero-shot baseline
python finetune_maia2.py --n_games 100 --seed 0 --lr 2e-5 --freeze_bn --no_dropout
python compare_runs.py finetune_results/test_preds_n0_s0.csv finetune_results/test_preds_n100_s0_lr2e-05_fbn_nodo.csv
python plot_learning_curve.py
python compare_control.py control_Optemm       # after running the control loop with --tag control_Optemm
```

Control experiment (train on the control player, test on Player 1). `--train_dir` points to the control player's nested training sets and `--tag` keeps the result files separate. Two protocols: early stopping on Player 1's validation set (default), and a fixed 4 epochs with no selection:

```
python finetune_maia2.py --n_games 100 --seed 0 --lr 2e-5 --freeze_bn --no_dropout --train_dir "control set/Optemm" --tag control_Optemm
python finetune_maia2.py --n_games 100 --seed 0 --lr 2e-5 --freeze_bn --no_dropout --train_dir "control set/Optemm" --fixed_epochs 4 --tag control_Optemm
```

Opening experiment (first 10 plies included). `build_opening_datasets.py` re-reads the saved PGN files (no new download), keeps exactly the same games in every split, and writes new CSVs with every move from ply 0 to `openings/` (original files are not modified). It prints an "OK" check per file comparing the rows with ply >= 10 to the old file. Then run the same fine-tuning commands with `--data_root openings --out_dir finetune_results_open`, and `phase_analysis.py` on that results folder:

```
python build_opening_datasets.py               # set MAIN_USER / CTRL_USER inside the script first

cd "Finetune Maia"
python finetune_maia2.py --n_games 0 --data_root openings --out_dir finetune_results_open
python finetune_maia2.py --n_games 100 --seed 0 --lr 2e-5 --freeze_bn --no_dropout --data_root openings --out_dir finetune_results_open
# repeat for 10, 25, 50, 100, 200 games and seeds 0, 1, 2; control runs add --train_dir "control set/Optemm" --tag control_Optemm

python phase_analysis.py                       # defaults to finetune_results_open
python phase_analysis.py --control "_fx4_control_Optemm"      # add the fixed-epoch control runs
python phase_analysis.py --control "_control_Optemm"          # or the early-stopped control runs
```

`phase_analysis.py` writes `phase_analysis.csv` and `phase_analysis.png` to the results folder.

Saved-model comparison (no training). Fine-tune with `--save_model` (about 90 MB per run, stored in `finetune_results/models/`), then:

```
python compare_saved_models.py                 # default: own 200 games vs control 200 games vs original
```

Data are public Lichess games downloaded through the Lichess API. Set the player usernames in the collection scripts; they are not part of this repository's results.

## Credits and references

- Maia: McIlroy-Young et al., KDD 2020. Maia-2: Tang et al., NeurIPS 2024. Individual models: McIlroy-Young et al., KDD 2022.
- Code and weights: https://github.com/CSSLab/maia-chess and https://github.com/CSSLab/maia2 (see their licenses; weights and data are not redistributed here).
- Leela Chess Zero (lc0): https://lczero.org
- Game data: https://lichess.org (public games).
