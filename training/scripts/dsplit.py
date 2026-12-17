"""Training win rates of the distillation run before / after an update number (default 1109: teachers solo-only).
    python dsplit.py [episodes.jsonl] [update]"""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/finetune-2p/work/spirenet/runs/DISTILL-6char-1to4/episodes.jsonl"
cut = int(sys.argv[2]) if len(sys.argv) > 2 else 1109
rows = [json.loads(line) for line in open(path)]


def wr(v):
    if not v:
        return "-"
    return "%5.1f%% floor %4.1f n=%d" % (100 * sum(g["result"] == "win" for g in v) / len(v), sum(g["floor"] for g in v) / len(v), len(v))


def seats(g):
    return g["lineup"].count("+") + 1


old = [g for g in rows if g["version_last"] < cut][-12000:]
new = [g for g in rows if g["version_first"] >= cut]
print("games after update", cut, ":", len(new))
third = max(1, len(new) // 3)
parts = (("before (last 12k games)", old), ("after, 1st third", new[:third]), ("after, 2nd third", new[third:2 * third]),
         ("after, 3rd third", new[2 * third:]))
for name, seg in parts:
    multi = [g for g in seg if seats(g) > 1]
    print(f"{name:24s} solo {wr([g for g in seg if seats(g) == 1])} | 2p {wr([g for g in seg if seats(g) == 2])} | "
          f"3p {wr([g for g in seg if seats(g) == 3])} | 4p {wr([g for g in seg if seats(g) == 4])}")
    print(f"{'':24s} multi all-REGENT {wr([g for g in multi if set(g['lineup'].split('+')) == {'REGENT'}])} | "
          f"multi with REGENT {wr([g for g in multi if 'REGENT' in g['lineup']])} | "
          f"multi no REGENT {wr([g for g in multi if 'REGENT' not in g['lineup']])}")
