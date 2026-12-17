"""Write the two-seat fine-tune run config for a released SpireNet checkpoint.

Run from spirenet/py:
    python -B ../../scripts/make_config.py --ckpt REGENT-S58-v8515-ema.pt --out ../../run.json

The model / tokenizer / PPO settings are copied from the checkpoint itself (``extra`` and ``config``), so the
network rebuilt from the config is the released one; the rest (rewards, rollout, learner options) comes from the
published 19M config S48. Only the lineup mix and the machine-dependent parts (GPUs, actors, hosts) are ours.
"""
from __future__ import annotations

import os as _os
import sys as _sys
_sys.path.insert(0, _os.getcwd())  # run from spirenet/py: the spire package

import argparse
import copy
import json
import math
import os
import subprocess
from pathlib import Path

import torch

TEMPLATE = "configs/runs/S48-defect-19m-kick-v01140.json"


def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
        return max(1, sum(1 for l in out.splitlines() if l.startswith("GPU ")))
    except Exception:  # noqa: BLE001
        return 1


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def cpu_count() -> float:
    """CPUs this process may use: in a container (AutoDL etc.) the cgroup quota, not the host's core count."""
    n = float(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8))
    v2 = _read("/sys/fs/cgroup/cpu.max")
    if v2 and not v2.startswith("max"):
        q, p = v2.split()[:2]
        n = min(n, int(q) / int(p))
    q1, p1 = _read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), _read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if q1 and p1 and int(q1) > 0:
        n = min(n, int(q1) / int(p1))
    return n


def mem_gb() -> float:
    """Memory this process may use: the cgroup limit if it is lower than the machine's RAM."""
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        total = 32 * 2**30
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        v = _read(p)
        if v and v.isdigit():
            total = min(total, int(v))
    return total / 2**30


def parse_mix(s: str) -> list[tuple[str, float]]:
    out = []
    for part in s.split(","):
        name, w = part.split("=")
        out.append((name.strip(), float(w)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-name", default="FT-regent-1to4")
    ap.add_argument("--mix", default="REGENT=0.2,REGENT+REGENT=0.5,REGENT+REGENT+REGENT=0.15,REGENT+REGENT+REGENT+REGENT=0.15",
                    help="lineup weights (per started game; longer 3-4 seat games take a larger share of samples); the solo share keeps solo play from being forgotten")
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--gpus", type=int, default=0, help="0 = count with nvidia-smi")
    ap.add_argument("--hosts", type=int, default=0, help="total game hosts; 0 = from CPU count and RAM")
    ap.add_argument("--hosts-per-actor", type=int, default=60)
    ap.add_argument("--micro-tokens", type=int, default=0, help="0 = from GPU memory")
    ap.add_argument("--random-ban", type=float, default=0.2, help="share of episodes with random card bans (S47: 0.2)")
    ap.add_argument("--duration", type=float, default=None, help="seconds; default: until a STOP file")
    ap.add_argument("--milestone-every", type=int, default=500, help="keep ckpt/u<N>.pt every N updates (~300 MB each)")
    ap.add_argument("--max-batch", type=int, default=0, help="actor inference batch cap (0 = template's 64)")
    ap.add_argument("--chars", default="", help="comma list of characters: every seat draws one at random; replaces --mix")
    ap.add_argument("--seat-mix", default="1=0.4,2=0.25,3=0.175,4=0.175", help="with --chars: share of games per seat count")
    ap.add_argument("--teachers", default="", help="multi-teacher kickstart: JSON file {CHARACTER: unified checkpoint}")
    ap.add_argument("--kick-pi", type=float, default=1.0)
    ap.add_argument("--kick-v", type=float, default=0.5)
    ap.add_argument("--fade-updates", type=int, default=1200, help="the teacher term stays until runs/<run>/KICK_RELEASE, then fades this long")
    ap.add_argument("--strict-masks", action="store_true", help="tokenizer: both action masks on (the unified teachers' setting)")
    ap.add_argument("--learner-graphs", choices=["on", "off"], default="on",
                    help="off: no CUDA graphs in the learner, so a routed teacher runs one teacher per micro-batch")
    ap.add_argument("--lr", type=float, default=0.0, help="0 = the checkpoint's")
    ap.add_argument("--warmup-updates", type=int, default=-1, help="-1 = the checkpoint's")
    ap.add_argument("--no-compile", action="store_true",
                    help="skip torch.compile (faster start, less RAM; slower steady state) - for small machines")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    extra, ppo_saved = ck["extra"], ck["config"]
    cfg = json.loads(Path(TEMPLATE).read_text(encoding="utf-8"))

    cfg["run_name"] = a.run_name
    cfg["seed"] = 20261209
    cfg["duration_s"] = a.duration

    tok = dict(cfg["tokenizer"])
    tok.update(extra["tokenizer"])
    tok["removal_ratings"] = "configs/removal-ratings.json"
    if a.strict_masks:
        tok["mask_dominated_potion_discard"] = True
        tok["mask_reward_relic_before_card"] = True
    cfg["tokenizer"] = tok

    mc = extra["model_config"]
    model = dict(cfg["model"])
    model["preset"] = "19m" if (mc["d_model"], mc["n_layers"]) == (384, 8) else "4m"
    for k in list(model):
        if k in mc and k not in ("preset", "override"):
            model[k] = mc[k]
    for k in ("public_inputs_v2", "random_ban_input", "structured_obs", "relic_mech", "class_mech", "tactical_mech"):
        if k in mc:
            model[k] = mc[k]
    cfg["model"] = model

    cfg["ppo"] = copy.deepcopy(ppo_saved)

    mix = parse_mix(a.mix)
    if a.chars:
        # every seat draws a character independently and uniformly: a lineup (a multiset) has the multinomial weight
        from itertools import combinations_with_replacement
        chars = sorted(c.strip().upper() for c in a.chars.split(","))
        seat_w = {int(k): float(v) for k, v in (x.split("=") for x in a.seat_mix.split(","))}
        mix = []
        for n, w in sorted(seat_w.items()):
            for combo in combinations_with_replacement(chars, n):
                perms = math.factorial(n)
                for c in set(combo):
                    perms //= math.factorial(combo.count(c))
                mix.append(("+".join(combo), w * perms / len(chars) ** n))
    cfg["episodes"] = {"lineups": [[n, w] for n, w in mix], "ascensions": [[a.ascension, 1.0]], "seeds": "rng",
                       "lineup_ascensions": [[n, [[a.ascension, 1.0]]] for n, _ in mix]}
    if mc.get("random_ban_input"):
        cfg["random_ban"] = {"p_episode": a.random_ban, "ban_frac": 0.3, "seed": 20261209}
    # the host must send what the tokenizer reads: the template's flags lack PUBLIC_INPUTS_V2 (8192), which the
    # Regent line needs (release manifest: reset_flags 15131). The first fine-tune (FT-regent-1to4) ran without it.
    from spire.schema import reset_flags_for
    cfg["actor"]["reset_flags"] = reset_flags_for(
        bool(tok.get("forecast")), cfg["actor"]["reset_flags"], calc=bool(tok.get("calc")),
        map_in_combat=bool(tok.get("route_summary")), known_draw_positions=bool(tok.get("known_draw_positions")),
        structured_obs=bool(tok.get("structured_obs")), public_inputs_v2=bool(tok.get("public_inputs_v2")))
    if a.lr:
        cfg["ppo"]["lr"] = a.lr
    if a.warmup_updates >= 0:
        cfg["ppo"]["warmup_updates"] = a.warmup_updates
    if a.teachers:
        spec = json.loads(Path(a.teachers).read_text(encoding="utf-8"))
        used = {c for n, _ in mix for c in n.split("+")}
        assert used <= set(spec), f"lineups use characters without a teacher: {sorted(used - set(spec))}"
        cfg["ppo"]["kickstart"] = {"teacher": str(Path(a.teachers).resolve()), "pi_coef": a.kick_pi, "v_coef": a.kick_v,
                                   "updates": 4000, "phase": 1, "fade_updates": a.fade_updates, "smooth": [[6, 0.05]]}

    gpus = a.gpus or gpu_count()
    vram = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 24.0
    if gpus >= 4:
        learner_dev, replica, actor_devs = "cuda:0", "cuda:1", [f"cuda:{i}" for i in range(2, gpus)]
    elif gpus >= 2:
        learner_dev, replica, actor_devs = "cuda:0", "", [f"cuda:{i}" for i in range(1, gpus)]
    else:
        learner_dev, replica, actor_devs = "cuda:0", "", ["cuda:0"]
    ncpu = cpu_count()
    # memory measured in a WSL2 run: learner ~10 GB, each actor ~5 GB, each game host ~0.2 GB
    hosts = a.hosts
    if not hosts:
        hosts = int(2.5 * ncpu)
        while hosts > 8 and 12 + 5 * math.ceil(hosts / a.hosts_per_actor) + 0.2 * hosts > 0.85 * mem_gb():
            hosts -= 4
    actors = max(1, math.ceil(hosts / a.hosts_per_actor))
    per_actor = max(1, math.ceil(hosts / actors))
    micro_tokens = a.micro_tokens or (32768 if vram >= 30 else 16384 if vram >= 20 else 8192)

    cfg["actor"].update(actors=actors, device="cuda", devices=actor_devs)
    if a.max_batch:
        cfg["actor"]["max_batch"] = a.max_batch
    cfg["hosts"].update(real_config="configs/hosts/linux_lowmem.toml", envs_per_actor=per_actor)
    cfg["learner"].update(device=learner_dev, replica_device=replica, micro_tokens=micro_tokens,
                          milestone_every_updates=a.milestone_every, allow_ppo_config_change=True)
    cfg["ppo"]["micro_tokens"] = micro_tokens
    cfg["ppo"]["micro_batch"] = min(cfg["ppo"].get("micro_batch", 4096), 4096 if vram >= 20 else 2048)
    cfg["eval"]["enabled"] = False
    if a.teachers:  # what an active kickstart refuses (spire.train check_acting / check_confident / check_pipeline)
        cfg["learner"].update(acting_weights="online", confident_keep=1.0, pipeline_prepare=False)
    if a.learner_graphs == "off":
        cfg["learner"]["cuda_graphs"] = False
    if a.no_compile:
        cfg["actor"]["compile"] = False
        cfg["learner"]["compile"] = False

    Path(a.out).write_text(json.dumps(cfg, indent=1), encoding="utf-8")

    # the config must rebuild exactly the released network
    from spire.train import load_config
    from spire.model import model_config_dict
    built = load_config(a.out)
    got = model_config_dict(built.model.config())
    diff = {k: (got.get(k), v) for k, v in mc.items() if got.get(k) != v}
    assert not diff, f"model config differs from the checkpoint: {diff}"
    seats = {}
    for n, w in mix:
        seats[n.count("+") + 1] = seats.get(n.count("+") + 1, 0.0) + w
    print(f"wrote {a.out}: cpus={ncpu:g} mem={mem_gb():.0f}GB gpus={gpus} learner={learner_dev} replica={replica or '-'} actors={actors}x{per_actor} "
          f"hosts={actors * per_actor} micro_tokens={micro_tokens} reset_flags={cfg['actor']['reset_flags']} "
          f"lineups={len(mix)} seats={ {k: round(v, 3) for k, v in sorted(seats.items())} } "
          f"kickstart={'on' if a.teachers else 'off'} learner_graphs={cfg['learner']['cuda_graphs']}")


if __name__ == "__main__":
    main()
