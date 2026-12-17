"""Turn a training checkpoint of the distillation run into the EMA-only file the SpireAdvisor server loads.

    python export_advisor.py <training ckpt.pt> <out dir> [label]

Writes <out dir>/UNIVERSAL-<label>-u<updates>-<samples>M-ema.pt (about 78 MB). "UNIVERSAL" in the file name is what
the server (server/infer.py, discover_universal_ckpt) looks for: in automatic model selection such a file is used for
every multi-seat game and for characters that have no checkpoint of their own.
Changes against the training file: only the EMA weights are kept; the vocab / catalog / removal-ratings paths become
the bare file names the advisor resolves next to its own vocab directory; the run label names no single character."""
import sys
from pathlib import Path

import torch

src, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
label = sys.argv[3] if len(sys.argv) > 3 else "distill"
ck = torch.load(src, map_location="cpu", weights_only=True)
c = dict(ck["counters"])
extra = dict(ck["extra"])
tok = dict(extra["tokenizer"])
tok["removal_ratings"] = "removal-ratings.json"
extra.update(tokenizer=tok, vocab="vocab.json", catalog="catalog.json", run=f"UNIVERSAL-{label}-6char-1to4",
             characters=["IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"], universal=True)
counters = {k: c[k] for k in ("version", "updates", "samples_seen", "ema_steps") if k in c}
counters["rules"] = dict(c.get("rules", {}))
out = {"format": ck.get("format", 1), "ema": ck["ema"], "extra": extra, "counters": counters, "config": ck["config"]}
name = f"UNIVERSAL-{label}-u{c['updates']}-{c['samples_seen'] // 1_000_000}M-ema.pt"
out_dir.mkdir(parents=True, exist_ok=True)
torch.save(out, out_dir / name)
torch.load(out_dir / name, map_location="cpu", weights_only=True)  # must stay loadable the way the server loads it
print(out_dir / name, (out_dir / name).stat().st_size)
