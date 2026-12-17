"""Greedy evaluation of one checkpoint on every lineup of a given size, in resumable chunks.

    python run_grid.py --seats 1 2 --seeds 200 [--workers 2] [--chunk 3]

Each chunk is one `spire.habit_eval` run (a few lineups x the first N panel seeds) written to
runs/s<seats>-n<seeds>/<chunk>/ ; a chunk whose summary.json is complete is skipped, so the script can be
stopped and started again. A watchdog kills the busiest game host of a run that has finished no game for
STALL_S seconds (habit_eval then replaces that host), as scripts/deval.sh did on the training server.
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "spirenet"
PANEL = HERE.parent / "finetune-2p" / "panel-regent-1to4-200.json"   # 200 fixed seeds, ascension 10
CKPT = HERE / "distill-final-u3734-291M.pt"
CHARS = ["DEFECT", "FOOL", "IRONCLAD", "NECROBINDER", "REGENT", "SILENT"]
STALL_S = 900
LOCK = threading.Lock()


def lineups(seats: int) -> list[str]:
    return ["+".join(c) for c in itertools.combinations_with_replacement(CHARS, seats)]


def say(msg: str, log: Path) -> None:
    line = time.strftime("%m-%d %H:%M:%S ") + msg
    with LOCK:
        print(line, flush=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def complete(out: Path, expected: int) -> bool:
    s = out / "summary.json"
    if not s.exists():
        return False
    try:
        d = json.loads(s.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    return not d.get("partial", True) and int(d.get("games", 0)) == expected


def newest_mtime(out: Path) -> float:
    ts = [p.stat().st_mtime for p in out.rglob("*.episodes.jsonl")]
    return max(ts) if ts else 0.0


def run_chunk(name: str, lus: list[str], seeds: list[str], base: dict, root: Path, envs: int, log: Path) -> bool:
    out = root / name
    expected = len(lus) * len(seeds)
    if complete(out, expected):
        return True
    out.mkdir(parents=True, exist_ok=True)
    panel = dict(base, name=name, seeds=seeds, lineups=lus)
    (out / "panel.json").write_text(json.dumps(panel, indent=1), encoding="utf-8")
    cmd = [sys.executable, "-B", "-m", "spire.habit_eval", "--checkpoint", str(CKPT), "--host-config", "configs/real_host.toml",
           "--panel", str(out / "panel.json"), "--habit", "baseline", "--commit-select", "on",
           "--removal-rule", "configs/removal-ratings.json", "--rules-mode", "free", "--envs", str(envs),
           "--gamelog-games", "0", "--out", str(out)]
    for attempt in (1, 2, 3):
        t0 = time.time()
        with (out / "log.txt").open("a", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, cwd=REPO / "py", stdout=lf, stderr=subprocess.STDOUT)
            last_kill = t0
            while proc.poll() is None:
                time.sleep(20)
                seen = max(newest_mtime(out), t0, last_kill)
                if time.time() - seen > STALL_S:
                    try:
                        kids = [k for k in psutil.Process(proc.pid).children(recursive=True) if "spirehost" in k.name().lower()]
                        if kids:
                            victim = max(kids, key=lambda k: sum(k.cpu_times()[:2]))
                            say(f"{name}: no game finished for {STALL_S}s, killing host pid {victim.pid}", log)
                            victim.kill()
                    except psutil.Error as e:
                        say(f"{name}: watchdog error {e!r}", log)
                    last_kill = time.time()
        if complete(out, expected):
            d = json.loads((out / "summary.json").read_text(encoding="utf-8-sig"))
            say(f"{name}: done {expected} games in {time.time() - t0:.0f}s ({d.get('decisions', 0) / max(1.0, d.get('seconds', 1.0)):.0f} decisions/s)", log)
            return True
        say(f"{name}: attempt {attempt} ended incomplete (exit {proc.returncode})", log)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seats", type=int, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=3)
    ap.add_argument("--envs", type=int, default=16)
    a = ap.parse_args()
    base = json.loads(PANEL.read_text(encoding="utf-8"))
    seeds = base["seeds"][: a.seeds]
    assert len(seeds) == a.seeds, "the panel has only 200 seeds"
    jobs: list[tuple[str, list[str], Path]] = []
    for k in a.seats:
        root = HERE / "runs" / f"s{k}-n{a.seeds}"
        ls = lineups(k)
        for i in range(0, len(ls), a.chunk):
            jobs.append((f"c{i // a.chunk:02d}", ls[i : i + a.chunk], root))
    log = HERE / "runs" / "progress.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    say(f"start: seats {a.seats}, {a.seeds} seeds, {len(jobs)} chunks, {a.workers} workers", log)
    it = iter(jobs)
    failed: list[str] = []

    def worker() -> None:
        while True:
            with LOCK:
                job = next(it, None)
            if job is None:
                return
            name, ls, root = job
            if not run_chunk(name, ls, seeds, base, root, a.envs, log):
                failed.append(f"{root.name}/{name}")

    threads = [threading.Thread(target=worker) for _ in range(a.workers)]
    for t in threads:
        t.start()
        time.sleep(45)  # stagger the host start-ups
    for t in threads:
        t.join()
    say(f"GRID-DONE seats {a.seats}: {len(jobs) - len(failed)}/{len(jobs)} chunks complete" + (f", FAILED {failed}" if failed else ""), log)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
