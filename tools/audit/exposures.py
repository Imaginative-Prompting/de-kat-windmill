"""Identify legacy time-only inventory grids and solved reference photos in saved track thumbnails."""

import json
from pathlib import Path
import sys

import cv2
import numpy as np


def identify(root, clip, request):
    refs = request["files"]
    track = root / "local/track" / clip
    if not (track / "thumbs.npy").is_file() or not (track / "frames.json").is_file():
        cameras = {c["frame"]: c for c in request["known"]}
        if not cameras:
            return []
        candidates = []
        for frame, c in cameras.items():
            im = cv2.imread(str(root / c["frame_file"]), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                candidates.append((c, cv2.resize(im, (96, 54), interpolation=cv2.INTER_AREA)))
        out = []
        for file in refs:
            im = cv2.imread(str(root / file), cv2.IMREAD_GRAYSCALE)
            if im is None or not candidates:
                continue
            v = cv2.resize(im, (96, 54), interpolation=cv2.INTER_AREA).astype(float).ravel()
            best = sorted(
                [
                    (float(np.corrcoef(v, preview.ravel())[0, 1]), n)
                    for n, (_, preview) in enumerate(candidates)
                ],
                reverse=True,
            )
            score, n = best[0]
            second = best[1][0] if len(best) > 1 else 0
            if score >= 0.97 and score - second >= 0.002:
                c = candidates[n][0]
                out.append(
                    dict(
                        file=file,
                        frame=c["frame"],
                        pts=c.get("pts"),
                        pts_s=c.get("pts_s") if c.get("pts_s") is not None else c["time_s"],
                        correlation=round(score, 6),
                        next_best=round(second, 6),
                    )
                )
        return out
    frames = json.loads((track / "frames.json").read_text())["frames"]
    thumbs = np.load(track / "thumbs.npy")
    h, w = thumbs.shape[1:]
    thumbs = thumbs.reshape(len(frames), -1).astype(np.float32)
    thumbs -= thumbs.mean(axis=1, keepdims=True)
    thumbs /= np.maximum(np.linalg.norm(thumbs, axis=1, keepdims=True), 1e-9)
    matches = []
    for path in sorted(set(refs)):
        im = cv2.imread(str(root / path), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        view = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        view -= view.mean()
        scores = thumbs @ (view / max(np.linalg.norm(view), 1e-9))
        first, second = np.argsort(scores)[-2:][::-1]
        # A visually ambiguous adjacent exposure must be identified by its producer.
        if scores[first] < 0.95 or scores[first] - scores[second] < 0.002:
            continue
        f = frames[first]
        matches.append(
            dict(
                file=path,
                frame=f["frame"],
                pts=f["pts"],
                pts_s=f["time_s"],
                correlation=round(float(scores[first]), 6),
                next_best=round(float(scores[second]), 6),
            )
        )
    return matches


if __name__ == "__main__":
    root, clip = Path(sys.argv[1]), sys.argv[2]
    print(json.dumps(identify(root, clip, json.load(sys.stdin))))
