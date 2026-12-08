#!/usr/bin/env python3
"""Structure scores side by side per frame range: a base score.json (e.g. the release's) against candidates' (tools/track/score.py).

    python3 tools/track/compare_scores.py <base score.json> <a-b,c-d,...> <candidate score.json> [...]

Prints, per range, the median 'excess' (F1 above chance) of the base and of each candidate over the frames all of them scored.
"""
import json, sys
import numpy as np

def load(p): return {r["frame"]: r for r in json.load(open(p))["per_frame"]}

base = load(sys.argv[1]); cands = [(p, load(p)) for p in sys.argv[3:]]
print("range".ljust(11), "base".rjust(7), *[p.split("/")[-3][:12].rjust(13) for p, _ in cands], "frames".rjust(7))
for rng in sys.argv[2].split(","):
    a, b = map(int, rng.split("-"))
    common = [n for n in range(a, b + 1) if n in base and all(n in c for _, c in cands)]
    if not common: continue
    print(rng.ljust(11), f"{np.median([base[n]['excess'] for n in common]):7.3f}",
          *[f"{np.median([c[n]['excess'] for n in common]):13.3f}" for _, c in cands], f"{len(common):7d}")
