"""
Rebuild the datasets so they INCLUDE the opening moves (the first 10 plies that were skipped before).

IMPORTANT: it keeps exactly the same games in every split as your existing files, so results stay comparable:
    test set/test_elo.csv, val set/val_elo.csv, training set/train_<N>_elo.csv,
    control set/<control player>/train_<N>_elo.csv
It re-reads the saved PGN files (no new download needed) and writes new CSVs, with every move of the player
from ply 0, into a separate folder:   data/openings/...   Your original files are never modified.

Save this file in your `data` folder (next to collect_player_games.py) and run:
    python build_opening_datasets.py

Check at the end: for every file it compares the number of rows with ply >= 10 to the row count of your old
file. They must be equal ("OK"); that proves the same games and positions were used.
"""
import os

import chess
import chess.pgn
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))

MAIN_USER, MAIN_PGN = "guilleo", os.path.join(BASE, "player_games.pgn")
CTRL_USER, CTRL_PGN = "Optemm", os.path.join(BASE, "games_Optemm.pgn")
OUT_ROOT = os.path.join(BASE, "openings")
SIZES = [10, 25, 50, 100, 200]


def to_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def positions_from_pgn(pgn_path, username):
    """Every move of `username` (from ply 0) in standard games, with own and opponent rating."""
    rows = []
    me = username.lower()
    with open(pgn_path, "r", encoding="utf-8") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            h = game.headers
            if h.get("Variant", "Standard") != "Standard":
                continue
            white, black = h.get("White", "").lower(), h.get("Black", "").lower()
            if me == white:
                color, e_self, e_opp = chess.WHITE, to_int(h.get("WhiteElo")), to_int(h.get("BlackElo"))
            elif me == black:
                color, e_self, e_opp = chess.BLACK, to_int(h.get("BlackElo")), to_int(h.get("WhiteElo"))
            else:
                continue
            if e_self is None or e_opp is None:
                continue
            game_id = h.get("Site", "").split("/")[-1]
            board = game.board()
            ply = 0
            for move in game.mainline_moves():
                if board.turn == color:
                    rows.append({"game_id": game_id, "date": h.get("UTCDate", ""), "ply": ply,
                                 "color": "white" if color == chess.WHITE else "black",
                                 "player_elo": e_self, "fen": board.fen(), "move": move.uci(),
                                 "elo_self": e_self, "elo_oppo": e_opp})
                board.push(move)
                ply += 1
    return pd.DataFrame(rows)


def ids_of(path):
    return set(pd.read_csv(path, usecols=["game_id"])["game_id"])


def row_count(path):
    return len(pd.read_csv(path, usecols=["game_id"]))


def write_split(all_pos, old_path, new_path, label):
    """New file = all positions (ply >= 0) of exactly the games found in the old file."""
    if not os.path.isfile(old_path):
        print(f"  skipped {label}: old file not found ({old_path})")
        return
    ids = ids_of(old_path)
    sub = all_pos[all_pos["game_id"].isin(ids)]
    os.makedirs(os.path.dirname(new_path), exist_ok=True)
    sub.to_csv(new_path, index=False)
    old_rows, check_rows = row_count(old_path), int((sub["ply"] >= 10).sum())
    status = "OK" if old_rows == check_rows else f"MISMATCH (old file {old_rows} rows, new file has {check_rows} with ply>=10)"
    print(f"  {label:34s} games {len(ids):4d} | positions {len(sub):6d} (ply>=10: {check_rows:6d}) | check: {status}")


print(f"Reading {MAIN_PGN}")
main_pos = positions_from_pgn(MAIN_PGN, MAIN_USER)
print(f"  {main_pos['game_id'].nunique()} games, {len(main_pos)} positions in total (all plies)\n")

print("Main player splits:")
write_split(main_pos, os.path.join(BASE, "test set", "test_elo.csv"),
            os.path.join(OUT_ROOT, "test set", "test_elo.csv"), "test set")
write_split(main_pos, os.path.join(BASE, "val set", "val_elo.csv"),
            os.path.join(OUT_ROOT, "val set", "val_elo.csv"), "val set")
for n in SIZES:
    write_split(main_pos, os.path.join(BASE, "training set", f"train_{n}_elo.csv"),
                os.path.join(OUT_ROOT, "training set", f"train_{n}_elo.csv"), f"training set / train_{n}")

if os.path.isfile(CTRL_PGN):
    print(f"\nReading {CTRL_PGN}")
    ctrl_pos = positions_from_pgn(CTRL_PGN, CTRL_USER)
    print(f"  {ctrl_pos['game_id'].nunique()} games, {len(ctrl_pos)} positions in total (all plies)\n")
    print("Control player training sets:")
    for n in SIZES:
        write_split(ctrl_pos, os.path.join(BASE, "control set", CTRL_USER, f"train_{n}_elo.csv"),
                    os.path.join(OUT_ROOT, "control set", CTRL_USER, f"train_{n}_elo.csv"),
                    f"control set / {CTRL_USER} / train_{n}")
else:
    print(f"\nControl PGN not found ({CTRL_PGN}); control training sets were not rebuilt.")

print(f"\nDone. New files are in {OUT_ROOT}")