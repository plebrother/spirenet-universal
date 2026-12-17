"""Turn a released (slim, EMA-only) SpireNet checkpoint into one that ``spire.train --resume-from`` accepts.

Run from spirenet/py:
    python -B ../../scripts/convert_ckpt.py --config ../../run.json --ckpt REGENT-S58-v8515-ema.pt --out init.pt

A learner is built on the CPU from the run config exactly as spire.train builds it; its online and EMA weights are
set to the released EMA weights, and it saves itself. So the optimizer groups, counters, RNG and config in the file
are the learner's own. What the release does not carry starts fresh:
  - Adam moments (the release has no optimizer state);
  - the update counter starts at 0, so ``ppo.warmup_updates`` ramps the learning rate up while Adam re-estimates
    its moments (a full-size first step from empty moments would move the policy too far).
The EMA warm-up counter is copied, so the acting (EMA) weights keep the released decay from the first update.
"""
from __future__ import annotations

import os as _os
import sys as _sys
_sys.path.insert(0, _os.getcwd())  # run from spirenet/py: the spire package

import argparse
import dataclasses
import hashlib
from pathlib import Path

import torch

from spire.learner import Learner
from spire.tokenize import Tokenizer
from spire.train import build_net, checkpoint_extra, load_config, load_vocab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = load_config(a.config)
    vocab, catalog = load_vocab(cfg)
    rel = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    assert vocab.hash == rel["extra"]["vocab_hash"], "vocab hash differs from the checkpoint's (wrong host build?)"
    assert catalog.hash == rel["extra"]["catalog_hash"], "catalog hash differs from the checkpoint's"
    # a kickstarted run resumes only from a checkpoint that carries kickstart counters: build the learner with the
    # run's teacher, so the saved file has them (u = 0, the teacher's sha256)
    kick = {}
    if cfg.ppo.kickstart.on:
        from spire.kickstart import load_teacher
        teacher, sha = load_teacher(cfg.ppo.kickstart.teacher, Tokenizer(vocab, cfg.tokenizer), catalog, cfg.model.config())
        # the release file is only looked at while training; this learner just saves itself
        kick = {"teacher": teacher, "teacher_sha256": sha, "release_file": Path(a.out).with_suffix(".KICK_RELEASE")}

    tok = Tokenizer(vocab, cfg.tokenizer)
    torch.manual_seed(cfg.seed)
    ls = cfg.learner
    ppo = dataclasses.replace(cfg.ppo, micro_tokens=ls.micro_tokens) if ls.micro_tokens else cfg.ppo
    net = build_net(cfg, tok, catalog)
    learner = Learner(net, tok, ppo, device="cpu", size_fn=lambda s: tok.config.bucket(s.n_tokens), fast=False,
                      acting_weights=ls.acting_weights, confident_keep=ls.confident_keep,
                      confident_tau=ls.confident_tau, confident_seed=cfg.seed,
                      confident_exempt_kinds=ls.confident_exempt_kinds,
                      confident_policy_only=ls.confident_policy_only,
                      confident_unbiased_mode=ls.confident_unbiased_mode, **kick)
    ema = rel["ema"]
    online = rel.get("model") or ema  # a full training checkpoint also has the online weights
    learner.model.load_state_dict(online)
    learner.ema.load_state_dict(ema)
    c = rel["counters"]
    learner.ema_steps = int(c.get("ema_steps", 1 << 30))
    if c.get("rules"):
        learner.rules_free_first = 0
    learner.version = learner.updates = learner.samples_seen = 0

    extra = checkpoint_extra(cfg, vocab, catalog)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    learner.save(a.out, extra=extra)

    # read it back the way --resume does and check the weights are the released ones
    check = Learner(build_net(cfg, tok, catalog), tok, ppo, device="cpu",
                    size_fn=lambda s: tok.config.bucket(s.n_tokens), fast=False,
                    acting_weights=ls.acting_weights, confident_keep=ls.confident_keep,
                    confident_tau=ls.confident_tau, confident_seed=cfg.seed,
                    confident_exempt_kinds=ls.confident_exempt_kinds,
                    confident_policy_only=ls.confident_policy_only,
                    confident_unbiased_mode=ls.confident_unbiased_mode, **kick)
    check.load(a.out, allow_config_change=False)
    for name, st, ref in (("model", check.model.state_dict(), online), ("ema", check.ema.state_dict(), ema)):
        for k, v in ref.items():
            assert torch.equal(st[k].to(v.dtype), v), f"{name}.{k} differs after reload"
    h = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()[:16]
    print(f"wrote {a.out}: {sum(v.numel() for v in ema.values()) / 1e6:.2f}M params, from "
          f"{Path(a.ckpt).name} (v{c['version']}, {c['samples_seen'] / 1e6:.0f}M samples), sha256 {h}...")


if __name__ == "__main__":
    main()
