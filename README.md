# SpireNet-Universal

**One [SpireNet](https://github.com/YuuLuo/spirenet) checkpoint that plays all six Slay the Spire 2 characters, in solo runs and in 2–4 player co-op with any mix of characters.**

[中文文档](README.zh-CN.md)

This is an unofficial community checkpoint. It was produced by fine-tuning and distilling from the checkpoints
that [YuuLuo](https://github.com/YuuLuo) released with SpireNet; see [What comes from the original author](#what-comes-from-the-original-author).
It is not affiliated with Mega Crit or with the SpireNet author.

| | |
|---|---|
| File | [`weights/UNIVERSAL-distill-u3734-291M-ema.pt`](weights/) (77.8 MB, EMA weights, SHA-256 in [`weights/SHA256SUMS`](weights/SHA256SUMS)) |
| Architecture | SpireNet `19m` preset (about 19 M parameters), unchanged |
| Characters | Ironclad, Silent, Defect, Regent, Necrobinder, Fool |
| Seats | 1–4, all seats controlled by the same network (team view) |
| Trained on | game v0.114.0 headless host, Ascension 10, standard mode |
| Training | 71 M samples Regent co-op fine-tune, then 291 M samples six-teacher distillation + PPO |
| License | MIT (same as upstream) |

## Results

Greedy play, Ascension 10, EMA weights, 100 fixed seeds per lineup, on the v0.114.0 headless training host with the
network controlling every seat. Brackets are 95 % Wilson intervals. These are the measurements taken at the end of
training (2026-12-10); per-game records are in [`results/u03734-291M/games.jsonl`](results/u03734-291M/games.jsonl).

| Lineup | Win rate | 95 % interval | Mean floor |
|---|---|---|---|
| Regent | 86 % | 77.9–91.5 | 47.1 |
| Defect | 80 % | 71.1–86.7 | 46.4 |
| Silent | 70 % | 60.4–78.1 | 45.5 |
| Ironclad | 69 % | 59.4–77.2 | 44.2 |
| Necrobinder | 59 % | 49.2–68.1 | 43.1 |
| Fool | 31 % | 22.8–40.6 | 41.3 |
| Necrobinder + Regent | 81 % | 72.2–87.5 | 44.2 |
| Defect + Ironclad | 76 % | 66.8–83.3 | 44.0 |
| Fool + Silent | 38 % | 29.1–47.8 | 41.8 |
| Defect + Regent + Silent | 88 % | 80.2–93.0 | 46.0 |
| Fool + Ironclad + Necrobinder | 91 % | 83.8–95.2 | 45.8 |
| Defect + Fool + Ironclad + Necrobinder | 97 % | 91.5–99.0 | 45.9 |

Only these 12 of the 209 possible lineups were measured during training. A full sweep over every 1–4 seat lineup is
in progress and will be added here.

For reference, the single-character teachers this model was distilled from score higher in solo play
(same host, Ascension 10, 200 seeds, measured by us): Silent 90.5 %, Defect 90.0 %, Regent 85.5 %, Ironclad 85.0 %,
Necrobinder 82.0 %, Fool 69.0 %. **If you only play solo, the original per-character checkpoints are the better
choice.** What this checkpoint adds is one network for every character and real multi-seat training.

### How the numbers moved during training

Same 100 seeds each time, greedy, EMA weights. "Start" is the Regent co-op fine-tune that the student began from.

| Lineup | Start | 24.6 M | 64.3 M | 107 M | 141 M¹ | 244 M | **291 M (released)** |
|---|---|---|---|---|---|---|---|
| Regent | 84 | 81 | 87 | 84 | 83 | 82 | **86** |
| Defect | 37 | 63 | 73 | 76 | 71 | 83 | **80** |
| Ironclad | 36 | 62 | 65 | 66 | 69 | 73 | **69** |
| Silent | 24 | 38 | 52 | 58 | 60 | 70 | **70** |
| Necrobinder | 4 | 38 | 51 | 56 | 64 | 68 | **59** |
| Fool | 1 | 20 | 39 | 43 | 39 | 47 | **31** |
| Necrobinder + Regent | 48 | 39 | 34 | 64 | 69 | 75 | **81** |
| Defect + Ironclad | 17 | 27 | 25 | 38 | 65 | 67 | **76** |
| Fool + Silent | 2 | 6 | 6 | 11 | 19 | 27 | **38** |
| Defect + Regent + Silent | 57 | 40 | 21 | 68 | 85 | 95 | **88** |
| Fool + Ironclad + Necrobinder | 18 | 25 | 18 | 64 | 88 | 85 | **91** |
| Defect + Fool + Ironclad + Necrobinder | 26 | 36 | 22 | 67 | 97 | 97 | **97** |

¹ The 141 M evaluation was cut short by a server shutdown at 87–91 games per lineup.

Two things are visible in this table and are explained in [Training](#training):

- Multi-seat lineups stalled or fell until 86 M samples, then rose sharply. That is the point where the teachers
  were restricted to solo-game samples.
- Between 244 M and 291 M, two-seat lineups rose by 6–11 points while solo Fool (47 → 31) and solo Necrobinder
  (68 → 59) fell. That is the period in which the teacher terms were being faded out.

## What comes from the original author

Everything this model is built on was written and trained by **YuuLuo** and released under the MIT license:

| From upstream | Used here as |
|---|---|
| [SpireNet](https://github.com/YuuLuo/spirenet) code at commit [`192d5c6`](https://github.com/YuuLuo/spirenet/tree/192d5c650e8156481db515c67fc5fa182e6c7a13): network, tokenizer, asynchronous PPO trainer, kickstart (teacher) loss, headless game host, evaluation tools | The whole training and evaluation stack. Our changes are the patch scripts in [`training/scripts`](training/scripts). |
| `REGENT-S58-v8515-ema.pt` from the [v2.1 release](https://github.com/YuuLuo/spirenet/releases/tag/v2.1) (663.7 M samples of upstream training) | **Initial weights** of our student, and the Regent teacher |
| `IRONCLAD-S49-v41954-ema.pt`, `SILENT-S35v3-v133333-ema.pt`, `DEFECT-S48-v31332-ema.pt`, `NECROBINDER-S50-v43692-ema.pt`, `FOOL-S44f-v186154-ema.pt` from the same release | **Teachers** for those five characters |
| Vocabulary, card/relic catalog and removal ratings shipped with the host | Used unchanged |

SHA-256 of the six upstream files we used:

```
9df4b0e869a022458eb61ce163fbf0227a0f36a7cff7135e5fb6c4188a4841f2  REGENT-S58-v8515-ema.pt
7834cb9f99c75aaee9eb7b919f4fcf1b2ed443b529907e9d014df23ee33fc686  IRONCLAD-S49-v41954-ema.pt
b3b7951fce2e4c98fad5dbe3165e62cd116ed1bb883838f62853fc3ed594c3dc  SILENT-S35v3-v133333-ema.pt
2d01ed05a3e529097b34e0dc906e9ce9b97beb3f5f1f783fbfcf468b24be774f  DEFECT-S48-v31332-ema.pt
6bc382f55902d4c4441d21909ce89d819ee787d1d82b4f337d38f704f41ab0f1  NECROBINDER-S50-v43692-ema.pt
c699cea2f6c8295ec1e2ce4eda685dfe451401ed8de6cf99e8e34c941f04a380  FOOL-S44f-v186154-ema.pt
```

What we contributed: the multi-seat fine-tune, the multi-teacher routing patch, the choice to restrict teachers to
solo samples, about 31 hours of training on a rented two-GPU server, and the measurements in this repository. The
network architecture is not ours and was not changed.

## Training

Two stages, both with upstream's asynchronous PPO on the real headless game host (game v0.114.0), Ascension 10 only.

### Stage 1 — Regent co-op fine-tune (71.1 M samples)

- **Start:** upstream `REGENT-S58-v8515-ema.pt`, a solo-only model.
- **Lineups:** 1, 2, 3 or 4 Regents; 20 % / 50 % / 15 % / 15 % of games.
- **Loss:** plain PPO, no teacher.
- **Result at 58.6 M samples** (200 seeds per seat count, paired with the original weights on the same seeds):

| Seats | Original | Fine-tuned | Change | McNemar p |
|---|---|---|---|---|
| 1 | 87.5 % | 81.5 % | −6.0 | 0.065 |
| 2 | 53.8 % | 66.5 % | +12.7 | 0.0016 |
| 3 | 63.6 % | 83.6 % | +20.0 | < 0.001 |
| 4 | 51.6 % | 84.7 % | +33.2 | < 0.001 |

This stage showed that a solo model learns co-op play from multi-seat self-play, at some cost in solo strength.
A configuration slip in this stage is listed under [Known issues](#known-issues).

### Stage 2 — six-teacher distillation with PPO (291 M samples)

- **Start:** the stage-1 checkpoint (71.1 M samples), optimizer reset, 100 warm-up updates.
- **Lineups:** every seat draws its character independently, 209 distinct lineups. By games: 40 % solo, 25 % two
  seats, 17.5 % three seats, 17.5 % four seats.
- **Teachers:** the six upstream per-character checkpoints. For each decision, the teacher of the *acting seat's
  character* provides the target (upstream's kickstart loss supports one teacher; routing by character is our patch).
- **Loss:** PPO + `1.0 × KL(teacher policy ‖ student)` + `0.5 × value distillation`, with 0.05 label smoothing on
  event decisions.
- **Teacher format.** Upstream requires teacher and student to share one tokenizer configuration, and the six released
  checkpoints do not. We converted them to the Regent format using upstream's lossless migrations
  (`migrate_public_inputs_v2` for Defect; that plus the structured-observation migration for Silent) and turned both
  action masks on. Solo win rates before/after conversion on 200 seeds: Regent 85.5/85.5, Ironclad 85.0/85.0,
  Necrobinder 82.0/82.0, Defect 89.5/90.0, Silent 92.0/90.5, Fool 69.0/69.0.

**Three phases, by training-sample count:**

| Samples | Teacher applies to | What happened |
|---|---|---|
| 0 – 86 M | every sample | Solo play of all six characters rose. Multi-seat play fell below the starting point: the teachers have only ever seen solo games, and their targets pulled the student back to solo habits, erasing the co-op behaviour from stage 1 within about 100 updates. |
| 86 M – 258 M | **solo-game samples only**; multi-seat samples train with PPO alone | Multi-seat win rates in training rose from about 2 % to 41 % / 67 % / 81 % (2 / 3 / 4 seats, with exploration noise), while solo play kept rising. |
| 258 M – 291 M | solo samples, coefficient fading linearly towards zero over 1,200 updates | Two-seat play improved further; solo Fool and Necrobinder regressed. Training ended at update 3,734 when the rented server shut down, with the teacher coefficient at about 65 % of its original value. **The released weights were never trained without a teacher.** |

**Hyperparameters** (full file: [`training/run/config.json`](training/run/config.json)):

| | |
|---|---|
| Optimizer | learning rate 3e-5 constant, weight decay 1e-4, EMA 0.998 |
| PPO | 1 epoch, minibatch 8,192, clip 0.2, entropy 0.0028, value coefficient 0.5, 77,824 samples per update |
| GAE | λ = 0.99, γ = 1.0 (potential shaping with γ = 0.9998) |
| Rewards | win +1.0, boss +0.1, elite +0.02, floor +0.01, death −0.1, HP potential 0.1 |
| Auxiliary heads | win 0.25, floors-remaining 0.1, post-combat HP 0.1 |
| Value head | HL-Gauss, 51 bins on [−0.5, 2.5] |
| Actors | 4 actor processes × 120 game hosts, sampling temperature 1.0, `reset_flags = 15131` |
| Hardware | 2 × RTX PRO 6000 Blackwell (96 GB), 44 CPU cores; learner on one GPU, actors and teachers on the other |
| Speed / duration | 3,400–4,100 samples per second; about 24 hours for stage 2, about 7 hours for stage 1 |

**Code changes to upstream** ([`training/scripts/patch_multiteacher.py`](training/scripts/patch_multiteacher.py), applied to commit `192d5c6`):

1. `spire/kickstart.py` — `ppo.kickstart.teacher` may be a JSON map from character to checkpoint. A `RoutedTeacher`
   sends each row to the teacher of the acting seat's character, and can run on a second GPU, compiled.
2. `spire/trainstep.py`, `spire/learner.py` — micro-batches are grouped by (length bucket, character) so each needs
   one teacher forward; rows from multi-seat games form a group that skips the teacher entirely (`_solo_only`).
3. `scripts/convert_ckpt.py` — converts a released checkpoint into a resumable kickstart run.

Compiling the teachers mattered more than moving them to a second GPU: an uncompiled teacher forward took 55 ms per
micro-batch against 8.6 ms compiled, and overall throughput went from about 2,500 to about 3,900 samples per second.

## Using the checkpoint

The file has the same layout as upstream's released checkpoints (`format`, `ema`, `extra`, `counters`, `config`) and
loads with upstream code:

```python
from spire.evalpanel import load_policy_net
V = "host/out/bin/SpireHost/release/vocab"          # written by upstream's host build
net, tok, version, extra = load_policy_net("UNIVERSAL-distill-u3734-291M-ema.pt", device="cuda",
                                           vocab_path=f"{V}/vocab.json", catalog_path=f"{V}/catalog.json")
```

To reproduce the evaluation, build upstream's host for game v0.114.0 and run a panel whose lineups are character
names joined by `+` in alphabetical order (`"DEFECT+IRONCLAD"`, `"FOOL+FOOL+SILENT"`):

```
python -m spire.habit_eval --checkpoint UNIVERSAL-distill-u3734-291M-ema.pt --panel panel.json \
  --habit baseline --commit-select on --removal-rule configs/removal-ratings.json --rules-mode free --envs 16 --out out
```

**Input format.** The network expects what the training host sends: one frame for the whole team (team view, every
seat's private zones visible), `N_SEATS` 1–4, host `reset_flags = 15131`, the Regent-format tokenizer with both action
masks on (the exact settings are in the checkpoint's `extra["tokenizer"]`). In a multi-seat combat frame the action
list is the union of every seat's legal actions; a mod picks the best action belonging to the seat it controls.

**In the game.** No published mod loads this checkpoint for co-op out of the box:

- [SpireAdvisor](https://github.com/YuuLuo/spire-advisor) is single-player.
- [SpireMate](https://github.com/SupaNeko/SpireMate) adds AI teammates to co-op, but it bundles the six
  per-character checkpoints and feeds each AI seat a single-seat observation. Using this checkpoint there would
  need the multi-seat team frame described above.

We ran this checkpoint in a real co-op game through a locally modified SpireAdvisor: the lobby owner hosts two AI
seats, game v0.115.0, from the lobby to the act-1 boss (351 decisions, no errors, every card choice made by the
model). That modification is not part of this repository.

## Known issues

- **Win-probability and floors-remaining heads are wrong on multi-seat frames.** At floor 1 of a four-seat run the
  model reports P(win) ≈ 0.5 % and about 16 floors left; the value head and the policy are fine. Cause: the run used
  `rollout.max_pending_steps = 1536`. Episodes longer than that have their early segments released before the outcome
  is known, with the win/floors targets masked, and multi-seat episodes run 1,400–2,700 decisions. Do not display
  those two outputs for multi-seat games. To avoid this in a new run, set `max_pending_steps` above the longest
  episode (at least 3,500 for four seats).
- **Solo Fool and Necrobinder are weak** (31 % and 59 %), well below their teachers (69 % and 82 %), and fell during the
  teacher fade-out. A checkpoint from before the fade-out exists but was not evaluated on its own, so it is not released.
- **Game version.** Trained and measured on v0.114.0. Game v0.115.0 changed the Fool's melody rules; no cards, relics
  or monsters were added or removed, so the vocabulary still matches, but Fool play may be worse than measured.
- **Stage-1 configuration slip.** The Regent fine-tune ran its hosts with `reset_flags = 6939` instead of 15131
  (missing `PUBLIC_INPUTS_V2`). Upstream's trainer appears to add that bit automatically when the tokenizer needs
  it, so this may have had no effect; we did not verify it line by line. Stage 2 used 15131.
- **Greedy evaluation is not bit-reproducible across machines.** Replaying the same seeds on a different GPU gave
  the same outcome in 17 of 18 games but different decision counts. Compare win rates, not individual games.
- Every number here is the model playing all seats. Win rates with human teammates were not measured.

## Repository layout

```
weights/             the released checkpoint and its SHA-256
results/             evaluation summaries for every checkpoint in the table above; per-game records for the release
training/run/        the run configuration and teacher map of stage 2
training/scripts/    configuration generator, teacher unification, upstream patch, evaluation and status scripts
```

The scripts were written for one rented Linux server and are published as a record of what was run, not as a
turnkey pipeline; paths such as `/root/autodl-tmp/finetune-2p` are that server's.

## License and credits

MIT, see [LICENSE](LICENSE). SpireNet and SpireAdvisor are © 2026 YuuLuo, MIT. Slay the Spire 2 belongs to Mega Crit;
no game files are included here.
