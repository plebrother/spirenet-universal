# SpireNet-Universal

**A single [SpireNet](https://github.com/YuuLuo/spirenet) checkpoint covering all six Slay the Spire 2 characters, for solo runs and for 2–4 seat co-op with arbitrary character combinations.**

[中文文档](README.zh-CN.md)

Unofficial community checkpoint, derived by fine-tuning and distillation from the checkpoints released with SpireNet
by [YuuLuo](https://github.com/YuuLuo) (see [Provenance](#provenance)). Not affiliated with Mega Crit or with the
SpireNet author.

| | |
|---|---|
| File | [`weights/UNIVERSAL-distill-u3734-291M-ema.pt`](weights/) (77.8 MB, EMA weights, SHA-256 in [`weights/SHA256SUMS`](weights/SHA256SUMS)) |
| Architecture | SpireNet `19m` preset (about 19 M parameters), unmodified |
| Characters | Ironclad, Silent, Defect, Regent, Necrobinder, Fool |
| Seats | 1–4; one network acts for every seat (team-view observation) |
| Environment | upstream headless host built against game v0.114.0, Ascension 10, standard mode |
| Training | 71 M samples of Regent multi-seat fine-tuning, then 291 M samples of six-teacher distillation + PPO |
| License | MIT (same as upstream) |

## Evaluation

### Protocol

- **Environment:** upstream headless host, game v0.114.0, Ascension 10, standard mode, `reset_flags = 15131`.
- **Policy:** EMA weights, greedy (argmax) action selection; the network controls every seat.
  Command: `spire.habit_eval --habit baseline --commit-select on --rules-mode free`.
- **Seeds:** a fixed list of 200 ([`training/run/eval-seeds-200.json`](training/run/eval-seeds-200.json)). An
  N-game evaluation uses the first N seeds, so all lineups are compared on identical seeds.
- **Statistics:** win rate over N games with the 95 % Wilson score interval. Games that end abnormally (host abort
  or stall-watchdog termination) are counted as losses; no game is excluded.

### Lineup sweep: one and two seats

All 6 one-seat and 21 two-seat lineups, 200 seeds each (5,400 games), run on 2026-12-17 on a single-GPU workstation
(RTX 4080 Laptop), not on the training server. Per-lineup data: [`results/sweep/lineups.csv`](results/sweep/lineups.csv);
per-game records: [`results/sweep/games.jsonl`](results/sweep/games.jsonl).

![Win rate for every one-seat and two-seat lineup](results/sweep/winrate-1-2-seat.png)

One seat, with the upstream per-character teacher under the same protocol (200 seeds) as baseline:

| Character | Win rate | 95 % interval | Mean floor | Teacher baseline |
|---|---|---|---|---|
| Regent | 83.0 % | 77.2–87.6 | 46.6 | 85.5 % |
| Defect | 78.5 % | 72.3–83.6 | 46.2 | 90.0 % |
| Silent | 77.5 % | 71.2–82.7 | 46.2 | 90.5 % |
| Ironclad | 70.5 % | 63.8–76.4 | 45.2 | 85.0 % |
| Necrobinder | 60.5 % | 53.6–67.0 | 43.2 | 82.0 % |
| Fool | 36.0 % | 29.7–42.9 | 40.0 | 69.0 % |

Solo win rate is below the teacher baseline for every character (−2.5 to −33 points). For solo-only use the upstream
per-character checkpoints are stronger; this checkpoint trades solo strength for one set of weights across characters
and for multi-seat training.

<details>
<summary>Two seats: all 21 lineups</summary>

| Lineup | Win rate | 95 % interval | Mean floor | Aborted games |
|---|---|---|---|---|
| Regent + Regent | 83.5 % | 77.7–88.0 | 45.1 | 5 |
| Necrobinder + Regent | 82.5 % | 76.6–87.1 | 44.5 | 1 |
| Ironclad + Regent | 82.0 % | 76.1–86.7 | 45.1 | 1 |
| Ironclad + Ironclad | 76.5 % | 70.2–81.8 | 44.8 | 0 |
| Regent + Silent | 74.5 % | 68.0–80.0 | 44.5 | 1 |
| Defect + Ironclad | 74.5 % | 68.0–80.0 | 44.3 | 0 |
| Ironclad + Necrobinder | 74.5 % | 68.0–80.0 | 44.3 | 0 |
| Defect + Regent | 72.0 % | 65.4–77.8 | 44.0 | 2 |
| Necrobinder + Necrobinder | 72.0 % | 65.4–77.8 | 42.5 | 0 |
| Ironclad + Silent | 71.5 % | 64.9–77.3 | 45.0 | 2 |
| Defect + Necrobinder | 66.5 % | 59.7–72.7 | 42.5 | 0 |
| Necrobinder + Silent | 64.0 % | 57.1–70.3 | 43.2 | 1 |
| Silent + Silent | 62.5 % | 55.6–68.9 | 44.8 | 3 |
| Defect + Silent | 61.0 % | 54.1–67.5 | 43.3 | 1 |
| Defect + Defect | 59.0 % | 52.1–65.6 | 43.2 | 0 |
| Fool + Regent | 58.0 % | 51.1–64.6 | 43.4 | 0 |
| Fool + Ironclad | 45.0 % | 38.3–51.9 | 42.6 | 0 |
| Fool + Necrobinder | 39.0 % | 32.5–45.9 | 40.0 | 0 |
| Fool + Silent | 37.5 % | 31.1–44.4 | 41.7 | 1 |
| Defect + Fool | 33.0 % | 26.9–39.8 | 41.5 | 0 |
| Fool + Fool | 22.0 % | 16.8–28.2 | 40.4 | 0 |

</details>

Summary of the two-seat results:

- **Range.** 22.0 % (Fool + Fool) to 83.5 % (Regent + Regent); 62.4 % pooled over the 21 lineups.
- **Per character**, pooled over the six lineups containing it: Regent 75.4 %, Ironclad 70.7 %, Necrobinder 66.4 %,
  Silent 61.8 %, Defect 61.0 %, Fool 39.1 %.
- **Fool.** The six lineups containing Fool are the six lowest (22.0–58.0 %); the other 15 lie in 59.0–83.5 %.
- **Mirror lineups against solo.** Regent 83.5 vs 83.0, Ironclad 76.5 vs 70.5, Necrobinder 72.0 vs 60.5,
  Silent 62.5 vs 77.5, Defect 59.0 vs 78.5, Fool 22.0 vs 36.0. Two-seat play is not uniformly weaker or stronger
  than solo; the sign depends on the character.
- **Abnormal terminations.** None in the 1,200 solo games. 18 of the 4,200 two-seat games (0.4 %): 17 host aborts
  (`AbortReason.HandlerFault`, an exception in the host while building a decision) and one game stopped by the
  stall watchdog after 37,937 decisions in an act-2 boss fight. All 18 are counted as losses.
- **Agreement with the training-time panel.** The nine lineups present in both evaluations differ by −3.0 to +7.5
  points, and every sweep value lies inside the training-time 95 % interval.

### Lineup sweep: four seats

All 126 four-seat lineups, 50 seeds each (6,300 games), run on 2026-12-17 and 2026-12-18 on the same workstation
under the same protocol. Per-lineup and per-game data are in the same two files as above.

![Win rate for every four-seat lineup](results/sweep/winrate-4-seat.png)

Each axis lists the 21 unordered pairs of characters; a cell is the lineup formed by its row pair and its column pair.
The matrix is symmetric, and a lineup appears once for each way of splitting it into two pairs.

![Four-seat win rate by number of copies of a character](results/sweep/winrate-4-seat-by-copies.png)

- **Range.** 82.0 % (Fool × 3 + Silent) to 100 % (11 lineups); 95.0 % pooled over the 126 lineups (5,982 of 6,300,
  95 % interval 94.4–95.5); median lineup 96 %. 119 of the 126 lineups are at or above 90 %.
- **Resolution.** With 50 games per lineup one game is 2 points, and the 95 % interval of a single lineup is wide
  (47 of 50 wins: 83.8–97.9). Most differences between individual lineups are within sampling error; the pooled
  figures below are the reliable ones.
- **Per character**, pooled over the 56 lineups containing it (2,800 games each): Necrobinder 96.1 %, Ironclad 95.8 %,
  Regent 94.9 %, Defect 94.9 %, Silent 94.1 %, Fool 93.9 %. The spread is 2.2 points, against 36.3 points across the
  same pooling at two seats.
- **Mirror lineups.** Defect 100 %, Ironclad 98 %, Necrobinder 96 %, Regent 90 %, Silent 88 %, Fool 84 %.
- **Seat count.** Pooled win rate is 67.7 % at one seat, 62.4 % at two and 95.0 % at four. The lowest four-seat lineup
  (82.0 %) is within 1.5 points of the highest one- and two-seat lineups (83.0 % and 83.5 %).
- **Losses.** 318 games are counted as losses: 125 played to a defeat (98 of them on floors 45–48, the last floors of a
  run) and 193 abnormal terminations.
- **Abnormal terminations.** 193 of 6,300 games (3.1 %): 190 host aborts (188 `AbortReason.HandlerFault`, one
  `GameTaskFault`, one `Stall`) and 3 games stopped by the stall watchdog. 161 of the 190 aborts occurred on floors
  45–48. Aborts are concentrated on few seeds: two of the 50 seeds account for 107 of them (aborted in 57 and 50 of
  the 126 lineups), and 26 seeds have none. 104 lineups have at least one aborted game (maximum 5). All 193 are
  counted as losses.
- **Episode length.** Mean 2,920 decisions, 95th percentile 3,618, maximum 5,094 (watchdog-stopped games excluded).
- **Agreement with the training-time panel.** Defect + Fool + Ironclad + Necrobinder: 98 % (49 of 50) in the sweep,
  97 % (100 seeds) in the training-time panel.

The 56 three-seat lineups were not swept; three-seat results are limited to the two lineups of the training-time
panel below.

### Training-time panel

12 lineups × 100 seeds, measured on the training server at the end of training (2026-12-10). Per-game records:
[`results/u03734-291M/games.jsonl`](results/u03734-291M/games.jsonl).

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

### Checkpoint progression

Win rate (%) on the same panel and seeds for seven stage-2 checkpoints. "Init" is the stage-1 checkpoint from which
the student was initialised; column headers are stage-2 training samples.

| Lineup | Init | 24.6 M | 64.3 M | 107 M | 141 M¹ | 244 M | **291 M (released)** |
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

¹ Interrupted by a server shutdown at 87–91 games per lineup.

The two trend changes correspond to changes of the distillation schedule described under [Training](#training):

- Multi-seat lineups stagnate or regress up to 86 M samples and rise afterwards. At 86 M the teacher loss was
  restricted to samples from solo games.
- From 244 M to 291 M the two-seat lineups gain 6–11 points while solo Fool (47 → 31) and solo Necrobinder (68 → 59)
  regress. This interval contains the start of the teacher-coefficient decay (258 M).

## Provenance

### Upstream components

Code and initial weights are by **YuuLuo**, released under the MIT license:

| Upstream component | Role here |
|---|---|
| [SpireNet](https://github.com/YuuLuo/spirenet) at commit [`192d5c6`](https://github.com/YuuLuo/spirenet/tree/192d5c650e8156481db515c67fc5fa182e6c7a13): network, tokenizer, asynchronous PPO trainer, kickstart (teacher) loss, headless game host, evaluation tools | Training and evaluation stack; patched as listed under [Modifications to upstream code](#modifications-to-upstream-code) |
| `REGENT-S58-v8515-ema.pt` from the [v2.1 release](https://github.com/YuuLuo/spirenet/releases/tag/v2.1) (663.7 M samples of upstream training) | Initial weights of the student; Regent teacher |
| `IRONCLAD-S49-v41954-ema.pt`, `SILENT-S35v3-v133333-ema.pt`, `DEFECT-S48-v31332-ema.pt`, `NECROBINDER-S50-v43692-ema.pt`, `FOOL-S44f-v186154-ema.pt` from the same release | Teachers for the other five characters |
| Vocabulary, card/relic catalog and removal ratings shipped with the host | Used unchanged |

SHA-256 of the six upstream checkpoints:

```
9df4b0e869a022458eb61ce163fbf0227a0f36a7cff7135e5fb6c4188a4841f2  REGENT-S58-v8515-ema.pt
7834cb9f99c75aaee9eb7b919f4fcf1b2ed443b529907e9d014df23ee33fc686  IRONCLAD-S49-v41954-ema.pt
b3b7951fce2e4c98fad5dbe3165e62cd116ed1bb883838f62853fc3ed594c3dc  SILENT-S35v3-v133333-ema.pt
2d01ed05a3e529097b34e0dc906e9ce9b97beb3f5f1f783fbfcf468b24be774f  DEFECT-S48-v31332-ema.pt
6bc382f55902d4c4441d21909ce89d819ee787d1d82b4f337d38f704f41ab0f1  NECROBINDER-S50-v43692-ema.pt
c699cea2f6c8295ec1e2ce4eda685dfe451401ed8de6cf99e8e34c941f04a380  FOOL-S44f-v186154-ema.pt
```

### Added in this repository

- Stage 1: multi-seat PPO fine-tune of the Regent checkpoint.
- Stage 2: six-teacher distillation with per-character teacher routing and a solo-only teacher mask. Both stages
  together took about 31 hours on a two-GPU server.
- The patch that implements routing and masking, the teacher format conversion, and the evaluation data.

The network architecture is upstream's and is unchanged.

## Training

Two stages. Both use upstream's asynchronous PPO against the headless host (game v0.114.0), Ascension 10 only.

### Stage 1: Regent multi-seat fine-tune (71.1 M samples)

- **Initialisation:** upstream `REGENT-S58-v8515-ema.pt`, trained on solo games only.
- **Lineups:** 1, 2, 3 or 4 Regents, sampled at 20 % / 50 % / 15 % / 15 % of games.
- **Loss:** PPO only, no teacher term.
- **Evaluation at 58.6 M samples** (200 seeds per seat count, paired with the initial weights on the same seeds):

| Seats | Initial | Fine-tuned | Δ (points) | McNemar p |
|---|---|---|---|---|
| 1 | 87.5 % | 81.5 % | −6.0 | 0.065 |
| 2 | 53.8 % | 66.5 % | +12.7 | 0.0016 |
| 3 | 63.6 % | 83.6 % | +20.0 | < 0.001 |
| 4 | 51.6 % | 84.7 % | +33.2 | < 0.001 |

Multi-seat self-play raises the 2–4 seat win rate of a solo-trained policy by 13–33 points, with a 6-point solo
regression that is not significant at the 5 % level. A host-flag discrepancy in this stage is listed under
[Limitations](#limitations).

### Stage 2: six-teacher distillation with PPO (291 M samples)

- **Initialisation:** stage-1 checkpoint at 71.1 M samples; optimizer state reset; 100 warm-up updates.
- **Lineups:** each seat samples its character independently (209 distinct lineups). By games: 40 % one seat, 25 % two,
  17.5 % three, 17.5 % four.
- **Teachers:** the six upstream per-character checkpoints. The target for a decision comes from the teacher of the
  acting seat's character. Upstream's kickstart loss takes a single teacher; per-character routing is added by the
  patch below.
- **Loss:** PPO + `1.0 × KL(teacher policy ‖ student)` + `0.5 × value distillation`; label smoothing 0.05 on event
  decisions.
- **Teacher format.** Upstream requires teacher and student to share one tokenizer configuration; the six released
  checkpoints differ. They were converted to the Regent configuration with upstream's lossless migrations
  (`migrate_public_inputs_v2` for Defect; that plus the structured-observation migration for Silent), with both action
  masks enabled. Solo win rate before/after conversion, 200 seeds: Regent 85.5/85.5, Ironclad 85.0/85.0,
  Necrobinder 82.0/82.0, Defect 89.5/90.0, Silent 92.0/90.5, Fool 69.0/69.0.

**Distillation schedule:**

| Samples | Teacher loss applied to | Observed effect |
|---|---|---|
| 0 – 86 M | all samples | Solo win rate rises for all six characters. Multi-seat win rate drops below the stage-1 level within about 100 updates: the teachers were trained on solo games only, and their targets on multi-seat frames override the co-op behaviour learned in stage 1. |
| 86 M – 258 M | **samples from solo games only**; multi-seat samples receive the PPO loss alone | Training-time multi-seat win rate (sampled actions) rises from about 2 % to 41 % / 67 % / 81 % for 2 / 3 / 4 seats; solo win rate continues to rise. |
| 258 M – 291 M | solo samples, coefficient decaying linearly towards zero over 1,200 updates | Two-seat win rate rises further; solo Fool and Necrobinder regress. Training stopped at update 3,734 (server shutdown) with the coefficient at about 65 % of its initial value. **The released weights were never trained with the teacher term at zero.** |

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
| Throughput / duration | 3,400–4,100 samples per second; about 24 hours for stage 2, about 7 hours for stage 1 |

### Modifications to upstream code

[`training/scripts/patch_multiteacher.py`](training/scripts/patch_multiteacher.py), applied to commit `192d5c6`:

1. `spire/kickstart.py`: `ppo.kickstart.teacher` accepts a JSON map from character to checkpoint. `RoutedTeacher`
   dispatches each row to the teacher of the acting seat's character; teachers can be placed on a second GPU and
   compiled.
2. `spire/trainstep.py`, `spire/learner.py`: micro-batches are grouped by (length bucket, character), so each needs a
   single teacher forward pass. Rows from multi-seat games form a separate group that skips the teacher
   (`_solo_only`).
3. `scripts/convert_ckpt.py`: converts a released checkpoint into a resumable kickstart run.

Teacher compilation had a larger effect on throughput than device placement: 55 ms per micro-batch uncompiled against
8.6 ms compiled, which raised end-to-end throughput from about 2,500 to about 3,900 samples per second.

## Usage

The file layout matches upstream's released checkpoints (`format`, `ema`, `extra`, `counters`, `config`) and loads with
upstream code:

```python
from spire.evalpanel import load_policy_net
V = "host/out/bin/SpireHost/release/vocab"          # written by upstream's host build
net, tok, version, extra = load_policy_net("UNIVERSAL-distill-u3734-291M-ema.pt", device="cuda",
                                           vocab_path=f"{V}/vocab.json", catalog_path=f"{V}/catalog.json")
```

To reproduce an evaluation, build upstream's host for game v0.114.0 and run a panel. Lineups are character names in
alphabetical order joined by `+` (`"DEFECT+IRONCLAD"`, `"FOOL+FOOL+SILENT"`):

```
python -m spire.habit_eval --checkpoint UNIVERSAL-distill-u3734-291M-ema.pt --panel panel.json \
  --habit baseline --commit-select on --removal-rule configs/removal-ratings.json --rules-mode free --envs 16 --out out
```

[`results/sweep/run_grid.py`](results/sweep/run_grid.py) runs this command over every lineup of a given seat count
in resumable chunks; [`results/sweep/make_charts.py`](results/sweep/make_charts.py) aggregates the output.

**Input format.** The network expects the frames of the training host: one frame per decision for the whole team
(team view, private zones of every seat visible), `N_SEATS` in 1–4, host `reset_flags = 15131`, and the Regent
tokenizer configuration with both action masks enabled (exact settings in the checkpoint's `extra["tokenizer"]`).
In a multi-seat combat frame the action list is the union of the legal actions of all seats; a client controlling a
subset of seats selects the highest-scoring action that belongs to one of its seats.

**Game integration.** No published mod loads this checkpoint for co-op without changes:

- [SpireAdvisor](https://github.com/YuuLuo/spire-advisor) supports single-player only.
- [SpireMate](https://github.com/SupaNeko/SpireMate) adds AI teammates to co-op but bundles the six per-character
  checkpoints and builds a single-seat observation for each AI seat. Using this checkpoint there requires the
  multi-seat team frame described above.

In-game validation was limited to one session with a locally modified SpireAdvisor build (not included): game
v0.115.0, lobby host plus two model-controlled seats, lobby to act-1 boss, 351 decisions, no errors and no rule-based
fallbacks.

## Limitations

- **Win-probability and floors-remaining heads are miscalibrated on multi-seat frames.** At floor 1 of a four-seat run
  the heads output P(win) ≈ 0.5 % and about 16 floors remaining; the value head and the policy are unaffected. Cause:
  `rollout.max_pending_steps = 1536`. Episodes longer than this limit have their early segments released before the
  outcome is known, with the win/floors targets masked, while two-seat episodes average about 1,500 decisions
  (maximum 2,688 in the sweep) and four-seat episodes about 2,900 (maximum 5,094). These two outputs should not be displayed for multi-seat games. For a new run, set `max_pending_steps` above the longest
  episode (at least 3,500 for four seats).
- **Solo Fool and Necrobinder** (36.0 % and 60.5 %) are far below their teachers (69.0 % and 82.0 %) and regressed
  during the teacher-coefficient decay. A checkpoint from before the decay exists but has not been evaluated and is
  not released.
- **Game version.** Trained and evaluated on v0.114.0. Game v0.115.0 changed the Fool's melody rules; no cards, relics
  or monsters were added or removed, so the vocabulary still matches, but Fool performance on v0.115.0 is unmeasured.
- **Stage-1 host flags.** The Regent fine-tune ran its hosts with `reset_flags = 6939` instead of 15131
  (`PUBLIC_INPUTS_V2` not set). Upstream's trainer appears to set this bit when the tokenizer requires it, in which
  case the discrepancy has no effect; this was not verified. Stage 2 used 15131.
- **Host aborts** count as losses and affect multi-seat lineups more than solo (0 of 1,200 solo games, 18 of 4,200
  two-seat games and 193 of 6,300 four-seat games in the sweep). In the four-seat sweep abnormal terminations
  outnumber played-out defeats (193 against 125).
- **Greedy evaluation is not bit-reproducible across machines.** Replaying 18 seeds on a different GPU reproduced the
  outcome of 17 games, with different decision counts. Win rates are comparable; individual games are not.
- **All results are self-play**, with the network controlling every seat. Win rates with human teammates have not
  been measured.

## Repository layout

```
weights/             released checkpoint and its SHA-256
results/sweep/       lineup sweep: per-lineup table, per-game records, charts, and the two scripts that produced them
results/<tag>/       training-time panel summaries for each checkpoint in the progression table;
                     per-game records for the released checkpoint
training/run/        stage-2 run configuration, teacher map, evaluation seed list
training/scripts/    configuration generator, teacher conversion, upstream patch, evaluation and status scripts
```

The scripts are published as a record of the commands that were run, not as a portable pipeline. Paths such as
`/root/autodl-tmp/finetune-2p` refer to the training server, and `results/sweep/run_grid.py` assumes the directory
layout of the evaluation workstation.

## License and credits

MIT, see [LICENSE](LICENSE). SpireNet and SpireAdvisor are © 2026 YuuLuo, MIT. Slay the Spire 2 belongs to Mega Crit;
no game files are included.
