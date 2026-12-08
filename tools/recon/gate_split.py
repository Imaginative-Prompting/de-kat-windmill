"""Split the block gate by what placed the model part each block shows.

  gate_split.py --evidence picks/2052-part-evidence.json --idmaps <dir with release/ and v4/ + *-blocks.npz>
      --states release=<states.npz> v4=<states.npz> --stretches door:467-536,... --out <dir>

A block belongs to a group (or a part) when at least --pure of its 25 ID pixels do. "own" = each camera set over its own
group blocks. "paired" = only the blocks of the frames that show the group under BOTH sets, so both are scored on the same
video pixels; only-A / only-B count the blocks one set fails and the other does not. The interval is a bootstrap over
2 s chunks of video (neighbouring frames are not independent). LAYOUT/LOOK are the gate's own block states.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

LAYOUT, LOOK = 9, 8


def group_table(evidence, names):
    """part id -> (group, evidence text)."""
    out = {0: ("nothing", "")}
    for i, name in names.items():
        hit = None
        for g, parts in evidence["groups"].items():
            if name in parts:
                hit = (g, parts[name])
        if hit is None:
            for rule in evidence["rules"]:
                if re.search(rule["match"], name):
                    hit = (rule["group"], rule["evidence"])
                    break
        out[i] = hit
    return out


def pure_label(ids, lut, need):
    """(F, 54, 96, 25) part ids -> (F, 54, 96) label when >= need pixels agree, else -1.
    need > 12 of 25, so a label that wins is also the middle value of the sorted 25."""
    lab = lut[ids]
    mid = np.partition(lab, 12, axis=-1)[..., 12]
    return np.where((lab == mid[..., None]).sum(-1) >= need, mid, -1).astype(np.int16)


def boot(fa, fb, n, chunk, seed=0, draws=4000):
    """95% interval of sum(fb)/sum(n) - sum(fa)/sum(n), resampling time chunks."""
    keys = np.unique(chunk)
    A = np.array([fa[chunk == k].sum() for k in keys], float)
    B = np.array([fb[chunk == k].sum() for k in keys], float)
    N = np.array([n[chunk == k].sum() for k in keys], float)
    pick = np.random.default_rng(seed).integers(0, len(keys), (draws, len(keys)))
    d = (B[pick].sum(1) - A[pick].sum(1)) / np.maximum(N[pick].sum(1), 1)
    return [round(100 * float(np.percentile(d, q)), 2) for q in (2.5, 97.5)]


def score(sa, sb, ma, mb, chunk):
    """sa/sb: states (F,54,96); ma/mb: bool masks of the group's blocks under each set."""
    both = ma & mb
    r = {}
    for key, s, m in (("A", sa, ma), ("B", sb, mb)):
        r[f"own_{key}"] = dict(blocks=int(m.sum()), layout=round(100 * float((s[m] == LAYOUT).mean()), 2) if m.any() else None,
                               look=round(100 * float((s[m] == LOOK).mean()), 2) if m.any() else None)
    if both.any():
        fa, fb = (sa == LAYOUT) & both, (sb == LAYOUT) & both
        n = both.sum((1, 2))
        r["paired"] = dict(blocks=int(both.sum()),
                           layout_A=round(100 * float(fa.sum() / both.sum()), 2), layout_B=round(100 * float(fb.sum() / both.sum()), 2),
                           look_A=round(100 * float(((sa == LOOK) & both).sum() / both.sum()), 2),
                           look_B=round(100 * float(((sb == LOOK) & both).sum() / both.sum()), 2),
                           only_A_fails=int((fa & ~fb).sum()), only_B_fails=int((fb & ~fa).sum()),
                           delta_layout_ci95=boot(fa.sum((1, 2)), fb.sum((1, 2)), n, chunk))
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--evidence", type=Path, required=True)
    ap.add_argument("--idmaps", type=Path, required=True)
    ap.add_argument("--states", nargs=2, required=True, help="nameA=states.npz nameB=states.npz")
    ap.add_argument("--stretches", required=True)
    ap.add_argument("--pure", type=int, default=20, help="of 25 ID pixels")
    ap.add_argument("--fps-frames", type=int, default=45, help="frames per bootstrap chunk (about 2 s)")
    ap.add_argument("--clear", type=int, nargs="*", default=[0, 2, 4, 8], help="margins (blocks) for the diagnostic")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    assert a.pure > 12, "--pure must be more than half of the 25 pixels"
    evidence = json.loads(a.evidence.read_text())
    sets = [s.split("=", 1) for s in a.states]
    data = {}
    for name, path in sets:
        ids = np.load(a.idmaps / f"{name}-blocks.npz")
        st = np.load(path)
        names = {int(k): v for k, v in json.loads((a.idmaps / name / "parts.json").read_text()).items()}
        row = {int(f): i for i, f in enumerate(st["frames"])}
        sel = np.array([row[int(f)] for f in ids["frames"]])
        data[name] = dict(frames=ids["frames"], ids=ids["ids"], states=st["states"][sel], names=names)
    (an, A), (bn, B) = ((n, data[n]) for n, _ in sets)
    assert np.array_equal(A["frames"], B["frames"]) and A["names"] == B["names"]
    frames, names = A["frames"], A["names"]
    table = group_table(evidence, names)
    groups = ["independent", "walk1", "mixed"]
    glut = np.array([groups.index(table[i][0]) if table[i][0] in groups else 3 for i in range(max(names) + 1)], np.int16)
    plut = np.arange(max(names) + 1, dtype=np.int16)
    g = {n: pure_label(data[n]["ids"], glut, a.pure) for n, _ in sets}
    p = {n: pure_label(data[n]["ids"], plut, a.pure) for n, _ in sets}
    stretches = [(s.split(":")[0], *map(int, s.split(":")[1].split("-"))) for s in a.stretches.split(",")]
    stretches.append(("all", stretches[0][1], stretches[-1][2]))
    out = dict(sets=[an, bn], pure_of_25=a.pure, stretches={})
    for sname, lo, hi in stretches:
        m = (frames >= lo) & (frames <= hi)
        if not m.any():
            continue
        chunk = frames[m] // a.fps_frames
        sa, sb = A["states"][m], B["states"][m]
        res = dict(frames=int(m.sum()), groups={}, parts={})
        for gi, gname in enumerate(groups):
            res["groups"][gname] = score(sa, sb, g[an][m] == gi, g[bn][m] == gi, chunk)
        res["groups"]["all blocks"] = score(sa, sb, np.ones(sa.shape, bool), np.ones(sa.shape, bool), chunk)
        share = {i: (int((p[an][m] == i).sum()) + int((p[bn][m] == i).sum())) for i in names}
        for i, c in sorted(share.items(), key=lambda t: -t[1]):
            if c >= 0.004 * 2 * m.sum() * 54 * 96:
                res["parts"][names[i]] = dict(group=table[i][0], **score(sa, sb, p[an][m] == i, p[bn][m] == i, chunk))
        out["stretches"][sname] = res
    # Diagnostic, added after the first result: where a part built off the old frame is misplaced for one set, the frame
    # shows it where that set's render shows something else. Score the independent blocks that stay clear of every walk-1
    # or mixed part (any pixel) in BOTH renders, at growing margins.
    other = {n: np.isin(glut[data[n]["ids"]], [1, 2]).any(-1) for n, _ in sets}
    near = other[an] | other[bn]
    clear = []
    for margin in a.clear:
        dil = np.stack([binary_dilation(f, structure=np.ones((3, 3), bool), iterations=margin) for f in near]) if margin else near
        row = dict(margin_blocks=margin, stretches={})
        for sname, lo, hi in stretches:
            m = (frames >= lo) & (frames <= hi)
            if m.any():
                row["stretches"][sname] = score(A["states"][m], B["states"][m], (g[an][m] == 0) & ~dil[m], (g[bn][m] == 0) & ~dil[m],
                                                frames[m] // a.fps_frames)
        clear.append(row)
    out["clear_of_other_parts"] = clear
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "split.json").write_text(json.dumps(out, indent=1))

    def line(label, r):
        o1, o2, q = r["own_A"], r["own_B"], r.get("paired")
        if q is None:
            return f"| {label} | {o1['layout']} / {o1['look']} ({o1['blocks']}) | {o2['layout']} / {o2['look']} ({o2['blocks']}) | - | - | - |"
        d = q["layout_B"] - q["layout_A"]
        return (f"| {label} | {o1['layout']} / {o1['look']} ({o1['blocks']}) | {o2['layout']} / {o2['look']} ({o2['blocks']}) | "
                f"{q['layout_A']} → {q['layout_B']} ({q['blocks']}) | {d:+.2f} [{q['delta_layout_ci95'][0]:+.2f}, "
                f"{q['delta_layout_ci95'][1]:+.2f}] | {q['only_A_fails']} / {q['only_B_fails']} |")

    md = [f"# Block gate split by what placed each part: {an} vs {bn}", "",
          "LAYOUT / LOOK % of blocks (block count). paired = the same blocks of the frames, showing the group under both camera "
          f"sets. Δ = {bn} minus {an} LAYOUT points on those, with a 95% interval over 2 s chunks (negative = {bn} better).", ""]
    for sname, res in out["stretches"].items():
        md += [f"## {sname} ({res['frames']} judged frames)", "",
               f"| group / part | {an} own | {bn} own | paired LAYOUT {an} → {bn} | Δ LAYOUT [95%] | fails only {an} / only {bn} |",
               "|---|---|---|---|---|---|"]
        md += [line(f"**{k}**", v) for k, v in res["groups"].items()]
        md += [line(f"{k} ({v['group']})", v) for k, v in res["parts"].items()]
        md.append("")
    md += ["## Diagnostic added after the result: independent blocks clear of walk-1 and mixed parts in both renders", "",
           f"| stretch | margin (blocks of 20 px) | paired LAYOUT {an} → {bn} (blocks) | Δ LAYOUT [95%] |", "|---|---|---|---|"]
    for row in clear:
        for sname, r in row["stretches"].items():
            q = r.get("paired")
            if q:
                md.append(f"| {sname} | {row['margin_blocks']} | {q['layout_A']} → {q['layout_B']} ({q['blocks']}) | "
                          f"{q['layout_B'] - q['layout_A']:+.2f} [{q['delta_layout_ci95'][0]:+.2f}, {q['delta_layout_ci95'][1]:+.2f}] |")
    md.append("")
    md += ["## What placed each part", "", "| part | group | evidence |", "|---|---|---|"]
    seen = {k for res in out["stretches"].values() for k in res["parts"]}
    for i, name in names.items():
        if name in seen:
            md.append(f"| {name} | {table[i][0]} | {table[i][1]} |")
    (a.out / "split.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:60]))


if __name__ == "__main__":
    main()
