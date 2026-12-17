"""Aggregate the lineup sweep and draw its charts.

    python make_charts.py --out <dir> [--seats 1 2 4]

Reads runs/s<seats>-n<seeds>/c*/games.jsonl (written by run_grid.py) and writes
    games.jsonl            one line per game: seats, lineup, seed, result, floor, decisions
    lineups.csv            one row per lineup: games, wins, win rate, Wilson 95 % interval, mean floor, aborted games
    winrate-1-2-seat.png   solo column + 6 x 6 two-seat matrix
    winrate-4-seat.png     21 x 21 pair-by-pair matrix of the 126 four-seat lineups
    winrate-4-seat-by-copies.png   four-seat win rate by how many seats a character takes
A chart is skipped when its seat count has not been run completely.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
# Order used on every axis: strongest solo character first (200-seed solo results).
CHARS = ["REGENT", "DEFECT", "SILENT", "IRONCLAD", "NECROBINDER", "FOOL"]
SEEDS = {1: 200, 2: 200, 3: 100, 4: 50}

# One-hue sequential ramp, light -> dark; inks and hairlines.
RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
        "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("winrate", RAMP)
INK, INK2, SURFACE = "#191919", "#666666", "#ffffff"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def nice(name: str) -> str:
    return name.capitalize()


def key(members) -> str:
    return "+".join(sorted(members))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


GAMES: list[dict] = []          # slim per-game records of every complete seat count


def load(seats: int) -> dict[str, dict]:
    """lineup -> {games, wins, floor}; empty when the run is missing or incomplete."""
    root = HERE / "runs" / f"s{seats}-n{SEEDS[seats]}"
    acc: dict[str, dict] = defaultdict(lambda: {"games": 0, "wins": 0, "floor": 0.0, "aborted": 0})
    slim: list[dict] = []
    for f in sorted(root.glob("c*/games.jsonl")):
        if not (f.parent / "summary.json").exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            g = json.loads(line)
            a = acc[key(g["lineup"].split("+"))]
            a["games"] += 1
            a["wins"] += bool(g["win"])
            a["floor"] += g["floor"]
            a["aborted"] += g["result"] not in ("win", "loss")   # host gave up on the game; counted as not won
            slim.append({"seats": seats, "lineup": key(g["lineup"].split("+")), "seed": g["seed"],
                         "result": g["result"], "floor": g["floor"], "decisions": g["decisions"]})
    want = [key(c) for c in itertools.combinations_with_replacement(CHARS, seats)]
    if any(acc[w]["games"] != SEEDS[seats] for w in want):
        missing = [w for w in want if acc[w]["games"] != SEEDS[seats]]
        print(f"seats {seats}: incomplete ({len(missing)} of {len(want)} lineups missing), skipped")
        return {}
    GAMES.extend(slim)
    return {w: acc[w] for w in want}


def rate(d: dict) -> float:
    return 100.0 * d["wins"] / d["games"]


def cell_text(ax, x, y, v, size):
    ax.text(x, y, f"{v:.0f}", ha="center", va="center", fontsize=size,
            color="#ffffff" if v >= 52 else INK)


def heat(ax, m, size, x0=0.0):
    """Cells of m with centres at (x0 + column, row), separated by a 2 px surface gap."""
    rows, cols = m.shape
    ax.pcolormesh(np.arange(cols + 1) + x0 - 0.5, np.arange(rows + 1) - 0.5, m, cmap=CMAP, vmin=0, vmax=100,
                  edgecolors=SURFACE, linewidth=2)
    ax.set_aspect("equal")
    if not ax.yaxis_inverted():
        ax.invert_yaxis()
    ax.tick_params(which="both", length=0)
    ax.set_frame_on(False)
    for r in range(rows):
        for c in range(cols):
            if not np.isnan(m[r, c]):
                cell_text(ax, c + x0, r, m[r, c], size)


def titles(ax, title, sub, dx=-80):
    """Title and grey subtitle above the plot, left-aligned with the row labels."""
    lines = sub.count("\n") + 1
    ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(dx, 10), textcoords="offset points",
                fontsize=9, color=INK2, va="bottom", annotation_clip=False)
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(dx, 16 + 13 * lines),
                textcoords="offset points", fontsize=14, fontweight="bold", va="bottom", annotation_clip=False)


def colorbar(fig, ax):
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 100))
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 25, 50, 75, 100])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=9)
    cb.set_label("win rate, %", fontsize=9)


def chart_1_2(solo, duo, out: Path):
    n = len(CHARS)
    gap = 1.35                                   # the two-seat matrix starts this far right of the solo column
    fig, ax = plt.subplots(figsize=(9.2, 6.6))
    heat(ax, np.array([[rate(solo[c])] for c in CHARS]), 13)
    heat(ax, np.array([[rate(duo[key((a, b))]) for b in CHARS] for a in CHARS]), 13, x0=gap)
    ax.set_xticks([0] + [gap + i for i in range(n)], ["Solo"] + [nice(c) for c in CHARS], fontsize=10)
    ax.set_yticks(range(n), [nice(c) for c in CHARS], fontsize=10)
    ax.annotate("teammate (diagonal = the same character twice)", xy=(gap + (n - 1) / 2, n - 0.5),
                xytext=(0, -26), textcoords="offset points", ha="center", va="top", fontsize=9, color=INK2,
                annotation_clip=False)
    colorbar(fig, ax)
    titles(ax, "Win rate alone and in two-seat co-op, %",
           "Ascension 10, greedy, 200 fixed seeds per lineup, the model plays every seat. "
           "95 % interval about ±6 points.")
    fig.savefig(out / "winrate-1-2-seat.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def chart_4(quad, out: Path):
    pairs = list(itertools.combinations_with_replacement(CHARS, 2))
    lab = [f"{nice(a)} + {nice(b)}" for a, b in pairs]
    m = np.array([[rate(quad[key(p + q)]) for q in pairs] for p in pairs])
    fig, ax = plt.subplots(figsize=(13.5, 12.5))
    heat(ax, m, 7.5)
    ax.set_xticks(range(len(pairs)), lab, fontsize=8.5, rotation=90)
    ax.set_yticks(range(len(pairs)), lab, fontsize=8.5)
    colorbar(fig, ax)
    titles(ax, "Four-seat win rate, %: one pair of seats by the other pair",
           "Ascension 10, greedy, 50 fixed seeds per lineup (95 % interval about ±13 points), the model "
           "plays every seat.\nThe matrix is symmetric, and a lineup appears once for each way of splitting it "
           "into two pairs: 126 lineups in 441 cells.", dx=-130)
    fig.savefig(out / "winrate-4-seat.png", dpi=170, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def chart_4_copies(quad, out: Path):
    m = np.full((len(CHARS), 5), np.nan)
    for i, c in enumerate(CHARS):
        for k in range(5):
            sel = [d for name, d in quad.items() if name.split("+").count(c) == k]
            m[i, k] = 100.0 * sum(d["wins"] for d in sel) / sum(d["games"] for d in sel)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    heat(ax, m, 13)
    ax.set_xticks(range(5), ["0", "1", "2", "3", "4"], fontsize=10)
    ax.set_yticks(range(len(CHARS)), [nice(c) for c in CHARS], fontsize=10)
    ax.set_xlabel("seats taken by that character (of 4)", fontsize=9, labelpad=8)
    colorbar(fig, ax)
    titles(ax, "Four-seat win rate by how many seats a character takes, %",
           "Pooled over every four-seat lineup with that many copies:\n"
           "2,800 / 1,750 / 1,050 / 250 / 50 games per cell, left to right.")
    fig.savefig(out / "winrate-4-seat-by-copies.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seats", type=int, nargs="+", default=[1, 2, 4])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = {k: load(k) for k in a.seats}
    with (out / "games.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for g in GAMES:
            f.write(json.dumps(g) + "\n")
    with (out / "lineups.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seats", "lineup", "games", "wins", "win_rate_pct", "ci95_low", "ci95_high", "mean_floor", "aborted"])
        for k in a.seats:
            for name, d in sorted(data[k].items(), key=lambda kv: -rate(kv[1])):
                lo, hi = wilson(d["wins"], d["games"])
                w.writerow([k, name, d["games"], d["wins"], f"{rate(d):.1f}", f"{lo:.1f}", f"{hi:.1f}",
                            f"{d['floor'] / d['games']:.1f}", d["aborted"]])
    if data.get(1) and data.get(2):
        chart_1_2(data[1], data[2], out)
        print("wrote winrate-1-2-seat.png")
    if data.get(4):
        chart_4(data[4], out)
        chart_4_copies(data[4], out)
        print("wrote winrate-4-seat.png, winrate-4-seat-by-copies.png")
    for k in a.seats:
        if data[k]:
            g = sum(d["games"] for d in data[k].values())
            wn = sum(d["wins"] for d in data[k].values())
            print(f"seats {k}: {len(data[k])} lineups, {g} games, overall {100 * wn / g:.1f}%")


if __name__ == "__main__":
    main()
