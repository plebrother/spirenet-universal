"""Progress of the multi-teacher distillation run (work/run.json): speed, how closely the student follows the teachers,
and training win rates per character (solo games) and per seat count.

    python3 scripts/dstatus.py [N]      N = recent training games per row (default 400)

kick_agree = share of decisions where the student's best action is the teacher's; kick_kl = how far the student's
action distribution is from the teacher's (0 = identical). Training games are played with exploration, so their win
rates sit below a greedy evaluation; read the trend.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

B = Path(__file__).resolve().parent.parent
W = B / "work"
run = json.loads((W / "run.json").read_text())["run_name"]
rd = W / "spirenet" / "runs" / run
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400


def rows(name, want=None):
    out = []
    p = rd / name
    if not p.exists():
        return out
    with open(p, encoding="utf-8", errors="replace") as f:
        for line in f:
            if want and want not in line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


L = rows("metrics.jsonl", '"kind": "learner"')
T = rows("metrics.jsonl", '"kind": "train"')
if not L:
    print(f"{run}: no learner update yet"); sys.exit(0)
last = L[-1]
a = L[max(0, len(L) - 11)]
sps = (last["samples_seen"] - a["samples_seen"]) / max(1e-9, last["t"] - a["t"]) if len(L) > 1 else 0.0
print(f"run {run}: {last['updates']} updates, {last['samples_seen'] / 1e6:.1f}M samples, {sps:,.0f} samples/s (last {last['updates'] - a['updates']} updates), "
      f"lr {last.get('lr', 0):.2e}, approx_kl {last.get('approx_kl', 0):.4f}, entropy {last.get('entropy', 0):.3f}")
k = last.get("kickstart") or {}
if k:
    span = [(r["updates"], r["kickstart"]) for r in L if r.get("kickstart")]
    def avg(lo, hi, key):
        v = [x[key] for u, x in span if lo <= u < hi and key in x]
        return sum(v) / len(v) if v else float("nan")
    n = last["updates"]
    print(f"  teacher term: pi_coef {k.get('pi_coef')}, v_coef {k.get('v_coef')}, released at update {k.get('release_update')}")
    print("  updates      kick_agree  kick_kl  kick_v")
    for lo, hi in sorted({(1, 21), (max(1, n // 2 - 10), n // 2 + 10), (max(1, n - 19), n + 1)}):
        print(f"  {lo:5d}-{hi - 1:<5d}  {avg(lo, hi, 'kick_agree'):9.3f}  {avg(lo, hi, 'kick_kl'):7.3f}  {avg(lo, hi, 'kick_v'):6.3f}")
if len(T) > 7:
    x, y = T[-7], T[-1]
    print(f"  actors: {(y['decisions'] - x['decisions']) / max(1e-9, y['t'] - x['t']):,.0f} decisions/s")

ep = [r for r in rows("episodes.jsonl") if r.get("result") in ("win", "loss")]
print(f"  finished training games: {len(ep)}   (first N vs last N = {N} games per row)")
def stat(sel):
    g = [r for r in ep if sel(r)]
    def f(part):
        return f"{sum(r['result'] == 'win' for r in part) / len(part):6.1%} floor {sum(r['floor'] for r in part) / len(part):4.1f}" if part else "      -          "
    return f"first {f(g[:N])}   last {f(g[-N:])}   games {len(g)}"
chars = sorted({c for r in ep for c in r["lineup"].split("+")})
print("  solo, by character:")
for c in chars:
    print(f"    {c:12s} {stat(lambda r, c=c: r['lineup'] == c)}")
print("  by seat count (all characters):")
for n in (1, 2, 3, 4):
    print(f"    {n} seat(s)    {stat(lambda r, n=n: r['lineup'].count('+') + 1 == n)}")
print("  multi-seat games that include the character:")
for c in chars:
    print(f"    {c:12s} {stat(lambda r, c=c: '+' in r['lineup'] and c in r['lineup'].split('+'))}")
