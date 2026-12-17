"""Paired comparison of 1-seat vs 2-seat games on the same seeds (games.jsonl from spire.habit_eval)."""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main(path):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    by = defaultdict(dict)
    for r in rows:
        r.setdefault("win", r.get("result") == "win")  # interim episodes.jsonl has only "result"
        by[r["lineup"]][r["seed"]] = r
    lineups = sorted(by, key=len)
    for lu in lineups:
        g = list(by[lu].values())
        k = sum(r["win"] for r in g)
        lo, hi = wilson(k, len(g))
        floors = sum(r["floor"] for r in g) / len(g)
        dec = sum(r["decisions"] for r in g) / len(g)
        secs = sum(r["seconds"] for r in g) / len(g)
        bosses = sum(r["bosses_won"] for r in g) / len(g)
        print(f"{lu:16s} n={len(g):4d} win={k/len(g):6.1%} [{lo:.1%}, {hi:.1%}]  floor={floors:5.1f}  "
              f"bosses={bosses:4.2f}  decisions={dec:6.0f}  sec/game={secs:5.1f}")
        deaths = defaultdict(int)
        for r in g:
            if not r["win"]:
                deaths[f"act{r.get('act')}/{r.get('room')}"] += 1
        if deaths:
            print("   losses by act/room:", dict(sorted(deaths.items(), key=lambda kv: -kv[1])))
    if len(lineups) == 2:
        a, b = lineups
        common = sorted(set(by[a]) & set(by[b]))
        both = sum(by[a][s]["win"] and by[b][s]["win"] for s in common)
        only_a = sum(by[a][s]["win"] and not by[b][s]["win"] for s in common)
        only_b = sum(by[b][s]["win"] and not by[a][s]["win"] for s in common)
        neither = len(common) - both - only_a - only_b
        n = only_a + only_b
        # exact two-sided McNemar (binomial on discordant pairs)
        p = 0.0
        if n:
            m = min(only_a, only_b)
            p = min(1.0, 2 * sum(math.comb(n, i) for i in range(m + 1)) / 2 ** n)
        print(f"\npaired on {len(common)} seeds: both win {both}, only {a} {only_a}, only {b} {only_b}, "
              f"neither {neither}; McNemar exact p = {p:.3g}")


if __name__ == "__main__":
    main(sys.argv[1])
