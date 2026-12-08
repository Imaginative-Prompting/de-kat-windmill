"""Two camera files through the block gate on equal terms, and the result by stretch of the walk.

  local/venv/bin/python tools/recon/gate_compare.py common <cameras A> <cameras B> <out A> <out B>
      Copies of both with "reliable" set to what BOTH call reliable: blocks.py then judges the same frames in the two runs,
      with the same median sharpness for its BLUR cause. Poses are untouched.
  local/venv/bin/python tools/recon/gate_compare.py report <blocks A.json> <blocks B.json> --names release,v4
      [--stretches door:467-536,stair:537-929,arrival:930-997,drive:998-2041] [--out compare.json]
      Per stretch, over the judged frames: LAYOUT and LOOK shares of all blocks, clean frames, the worst frame, and in how
      many frames B has fewer / more LAYOUT blocks than A.
"""
import argparse
import json
from pathlib import Path

import numpy as np

BLOCKS = 96 * 54  # blocks.py's grid


def common(a):
    docs = [json.loads(Path(p).read_text()) for p in (a.cameras_a, a.cameras_b)]
    ok = [{r["frame"]: bool(r.get("reliable")) for r in d["frames"]} for d in docs]
    for d, path in zip(docs, (a.out_a, a.out_b)):
        dropped = 0
        for r in d["frames"]:
            both = ok[0].get(r["frame"], False) and ok[1].get(r["frame"], False)
            dropped += bool(r.get("reliable")) and not both
            r["reliable"] = both
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(d) + "\n")
        print(f"{path}: {sum(r['reliable'] for r in d['frames'])} reliable in both ({dropped} dropped here)")


def summary(rows):
    n = len(rows)
    if not n:
        return dict(frames=0)
    layout = np.array([r["LAYOUT"] for r in rows])
    look = np.array([r["LOOK"] for r in rows])
    w = int(np.argmax(layout))
    return dict(frames=n, layout_pct=round(float(layout.sum()) / (n * BLOCKS) * 100, 2),
                look_pct=round(float(look.sum()) / (n * BLOCKS) * 100, 2), clean_frames=int(((layout + look) == 0).sum()),
                worst_frame=rows[w]["frame"], worst_layout_pct=round(float(layout[w]) / BLOCKS * 100, 1))


def report(a):
    names = a.names.split(",")
    runs = [{r["frame"]: r for r in json.loads(Path(p).read_text())["per_frame"]} for p in (a.blocks_a, a.blocks_b)]
    judged = sorted(f for f in runs[0] if f in runs[1] and runs[0][f]["reliable"] and runs[1][f]["reliable"])
    out = dict(names=names, inputs=[a.blocks_a, a.blocks_b], stretches={})
    spans = [s.split(":") for s in a.stretches.split(",")]
    spans.append(["all", f"{min(judged)}-{max(judged)}"])
    for label, span in spans:
        lo, hi = map(int, span.split("-"))
        frames = [f for f in judged if lo <= f <= hi]
        row = {names[k]: summary([runs[k][f] for f in frames]) for k in (0, 1)}
        d = np.array([runs[1][f]["LAYOUT"] - runs[0][f]["LAYOUT"] for f in frames])
        row["frames_range"] = span
        row[f"{names[1]}_fewer_layout_in_frames"] = int((d < 0).sum())
        row[f"{names[1]}_more_layout_in_frames"] = int((d > 0).sum())
        out["stretches"][label] = row
        print(f"{label:8s} f{span:9s} judged {len(frames):4d} | " + " | ".join(
            f"{n}: LAYOUT {row[n].get('layout_pct')}%  LOOK {row[n].get('look_pct')}%  clean {row[n].get('clean_frames')}"
            f"  worst f{row[n].get('worst_frame')} {row[n].get('worst_layout_pct')}%" for n in names)
            + f" | {names[1]} better/worse LAYOUT in {int((d < 0).sum())}/{int((d > 0).sum())} frames")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("common")
    for k in ("cameras_a", "cameras_b", "out_a", "out_b"):
        c.add_argument(k)
    c.set_defaults(run=common)
    r = sub.add_parser("report")
    r.add_argument("blocks_a")
    r.add_argument("blocks_b")
    r.add_argument("--names", required=True)
    r.add_argument("--stretches", default="door:467-536,stair:537-929,arrival:930-997,drive:998-2041")
    r.add_argument("--out")
    r.set_defaults(run=report)
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
