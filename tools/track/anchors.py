"""Identify the exposure in each model-world anchor by searching the decoded pictures."""
import argparse
import json
from pathlib import Path
import re

import cv2
import numpy as np

from decode import ROOT, TRACK, write_json


def match_anchors(clip):
    root = TRACK / clip
    meta = json.loads((root / "frames.json").read_text())
    thumbs = np.load(root / "thumbs.npy").reshape(len(meta["frames"]), -1).astype(np.float32)
    thumbs -= thumbs.mean(axis=1, keepdims=True)
    thumbs /= np.maximum(np.linalg.norm(thumbs, axis=1, keepdims=True), 1e-9)
    rows = []
    for file in sorted((ROOT / "local/bake").glob("cameras_*.json")):
        if ".pre-" in file.name:
            continue
        doc = json.loads(file.read_text())
        items = [(r["key"], r) for r in doc["frames"]] if isinstance(doc.get("frames"), list) else doc.items()
        for key, row in items:
            if not isinstance(row, dict) or not all(k in row for k in ("pos", "ypr", "file_rel")):
                continue
            if re.search("reject|candidate", row.get("status", ""), re.I) or row.get("source") == "commons":
                continue
            if str(clip) not in " ".join(str(v) for v in (key, doc.get("clip"), row.get("clip"), row["file_rel"], row.get("note"))):
                continue
            path = ROOT / row["file_rel"]
            ref = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if ref is None:
                raise ValueError(f"Anchor {key} missing image {path}")
            small = cv2.resize(ref, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            small -= small.mean()
            scores = thumbs @ (small / np.linalg.norm(small))
            best = int(scores.argmax())
            if scores[best] < .88:
                continue  # A different clip, or not the originally framed image.
            second = int(np.argsort(scores)[-2])
            pose_id = row.get("id", key).replace("rr_", "rr-")
            label_file = ROOT / f"spec/placement/{pose_id}.json"
            controls = json.loads(label_file.read_text())["controls"] if label_file.is_file() else []
            rows.append(dict(id=pose_id, frame=best, time_s=meta["frames"][best]["time_s"],
                source_file=str(file.relative_to(ROOT)), file_rel=row["file_rel"],
                reference_width=ref.shape[1], reference_height=ref.shape[0],
                correlation=float(scores[best]), second_frame=second, second_correlation=float(scores[second]),
                pos=row["pos"], ypr=row["ypr"], source_role=row.get("role"), solved_on=row.get("solved_on"), anchor_rms_px=row.get("rms_px", row.get("rms_px_4k")),
                controls=[c for c in controls if "model_xyz" in c and "his" in c]))
    rows.sort(key=lambda r: (r["frame"], r["id"]))
    write_json(root / "anchors.json", rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", choices=["2053", "2052"])
    for row in match_anchors(parser.parse_args().clip):
        print(row["id"], row["frame"], round(row["time_s"], 4), round(row["correlation"], 5))
