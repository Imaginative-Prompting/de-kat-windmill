"""Check the delivered 1K PNGs against the mesh, source frames and per-frame Blender observations."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(directory, frames):
    manifest = json.loads((directory / "manifest.json").read_text())
    geometry = json.loads((directory / "geometry.json").read_text())
    assert digest(Path(manifest["sourceGlb"])) == geometry["sourceSha256"] == manifest["sourceSha256"]
    size = manifest["size"]
    assert size == 1024 and manifest["uvLayer"] == "UVMap_Footage"
    assert {s.removeprefix("part:") for s in manifest["objects"]} == set(geometry["targets"])
    assert (directory / "runner-uv.blend").is_file()
    for frame in manifest["frames"]:
        assert digest(frames / frame["file"]) == frame["sourcePngSha256"]

    def read(filename):
        image = cv2.imread(str(directory / filename), cv2.IMREAD_UNCHANGED)
        assert image is not None and image.shape[:2] == (size, size), filename
        return image

    for part, item in manifest["objects"].items():
        name = part.removeprefix("part:")
        coverage = read(item["coverage"])
        seen = coverage != 0
        assert np.all(coverage[seen] == 255) and seen.sum() == item["coveredTexels"] > 0
        counts = read(item["viewCount"])
        np.testing.assert_array_equal(seen, counts > 0)
        assert (counts > 1).sum() == item["multipleViewTexels"] and counts.max() == item["maxViews"]
        expected = np.zeros(size*size, np.uint8)
        for frame in manifest["frames"]:
            number = frame["frame"]
            if name in geometry["samples"][str(number)]:
                with np.load(directory / "observations" / f"{name}-{number}.npz") as observation:
                    indices = observation["idx"]
                    assert (observation["weight"] > 0).all() and np.unique(indices).size == len(indices)
                    expected[indices] += 1
        np.testing.assert_array_equal(expected.reshape(size, size), counts)
        for filename in (item["albedo"], item["observed"]):
            image = read(filename)
            assert image.shape == (size, size, 4)
            np.testing.assert_array_equal(image[:, :, 3], coverage)
            assert not image[~seen].any()
        if "surfaceMasks" in item:
            masks = [read(filename) > 0 for filename in item["surfaceMasks"].values()]
            np.testing.assert_array_equal(np.sum(masks, axis=0), seen)
        with np.load(directory / item["uv"]) as chart:
            assert chart["uv"].shape == (len(chart["loopVertices"]), 2)
            assert np.isfinite(chart["uv"]).all()
            assert chart["loopVertices"].max() < len(chart["vertexPositions"])
        assert item["coveredTexels"] == sum(item["observedTexelsBySurface"].values())
        fraction = 100 * seen.sum() / item["addressableTexels"]
        print(f"{part}: {seen.sum():,} supported texels, {fraction:.1f}% of its chart")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--frames", type=Path, default=Path("local/projection/2036"))
    args = parser.parse_args()
    verify(args.directory, args.frames)
