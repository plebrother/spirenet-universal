"""Bring the six released checkpoints to ONE input format so that a single student can be distilled from all of them.

Target = the Regent line's tokenizer (structured_obs, public_inputs_v2, known_draw_positions) with both action masks on
(mask_dominated_potion_discard, mask_reward_relic_before_card: the stricter setting, so no teacher is offered an action
it never saw as legal).  Steps per checkpoint: the repo's own lossless migrations (structured_obs, public_inputs_v2)
where the checkpoint lacks them, then the tokenizer flags are set.  Run from spirenet/py.
    python unify_teachers.py <teachers_dir> <regent.pt> <vocab.json> <catalog.json>
"""
import json, os, subprocess, sys
from pathlib import Path
import torch

src_dir, regent, vocab, catalog = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
out_dir = src_dir / "unified"; out_dir.mkdir(exist_ok=True)
files = {p.name.split("-")[0]: p for p in sorted(src_dir.glob("*-ema.pt"))}
files["REGENT"] = regent
FLAGS = {"known_draw_positions": True, "mask_dominated_potion_discard": True, "mask_reward_relic_before_card": True}
ref_tok = None
for name in ("REGENT", "IRONCLAD", "NECROBINDER", "FOOL", "DEFECT", "SILENT"):
    if name not in files:
        print(f"{name}: missing, skipped"); continue
    cur = files[name]
    ck = torch.load(cur, map_location="cpu", weights_only=True)
    mc = ck["extra"]["model_config"]; steps = []
    for flag, mod in (("structured_obs", "spire.structured_obs_migration"), ("public_inputs_v2", "spire.migrate_public_inputs_v2")):
        if not mc.get(flag):
            nxt = out_dir / f"{name}.{flag}.tmp.pt"
            subprocess.run([sys.executable, "-B", "-m", mod, "--src", str(cur), "--dst", str(nxt), "--vocab", vocab,
                            "--catalog", catalog, "--overwrite"], check=True, stdout=subprocess.DEVNULL)
            cur = nxt; steps.append(flag)
    ck = torch.load(cur, map_location="cpu", weights_only=True)
    tok = dict(ck["extra"]["tokenizer"]); changed = {k: (tok.get(k), v) for k, v in FLAGS.items() if tok.get(k) != v}
    tok.update(FLAGS); ck["extra"]["tokenizer"] = tok
    dst = out_dir / f"{name}.pt"; torch.save(ck, dst)
    for t in out_dir.glob(f"{name}.*.tmp.pt"): os.remove(t)
    cmp = {k: v for k, v in tok.items() if k != "removal_ratings"}
    if ref_tok is None: ref_tok = cmp
    same = cmp == ref_tok
    print(f"{name:12s} migrations {steps or '-'}  flags changed {changed or '-'}  params {sum(v.numel() for v in ck['ema'].values()):,}  "
          f"tokenizer == REGENT-unified: {same}")
    if not same: print("   differs:", {k: (cmp.get(k), ref_tok.get(k)) for k in set(cmp) | set(ref_tok) if cmp.get(k) != ref_tok.get(k)})
