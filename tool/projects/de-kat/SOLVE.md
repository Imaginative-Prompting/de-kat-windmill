# De Kat full-rate SIFT comparison

The portable runner used a fresh database, the untouched IMG_2053 original, all 1,877 proxies, pycolmap 4.2.1, a RADIAL camera seeded at 836.3228 px, 14 CPU threads, sequential overlap 20 with quadratic offsets, loop detection and the pinned vocabulary. See the exact command in [WORKFLOW.md](../../WORKFLOW.md). The reference is [the track lane's first run](../../../tools/track/reference-2053-sift.json) at f9a99cf. The results below measure image-space reconstruction; both runs lacked an accepted metric alignment.

| Measurement | Track reference | Portable run |
|---|---:|---:|
| Frames offered | 1,877 | 1,877 |
| SIFT keypoints | 3,874,411 | 3,874,411 |
| Connected component sizes after rotation filtering | 1,568 / 294 / 3 / 3 | 1,568 / 294 / 3 / 3 |
| Unique registered frames after mapping | 1,678 | 1,868 |
| Final model sizes | 1,381 / 294 / 3 | 1,568 / 294 / 3 / 3 |
| Largest model points | 66,981 | 88,351 |
| Largest model mean reprojection, 1920×1080 px | 1.04024 | 1.00781 |
| Largest model fitted focal, px | 835.0134 | 835.1102 |
| Second model mean reprojection, px | 0.99655 | 0.99977 |

Both SQLite databases contain byte-identical keypoint and descriptor arrays when joined by **image name** for every frame. Only 1,014 of the 1,877 database image IDs matched between runs. Both logs agree on the image counts at rotation filtering. The first observed difference in the largest component's logged track counts is 151,006 vs 179,812 candidate tracks before filtering. These measurements localize the divergence downstream of extraction; they do not isolate which matching or mapping operation caused it. The portable run's two three-frame reconstructions have only eight and four sparse points and divergent intrinsics. The extra registrations need inspection across fast turns and controls.

The portable run took 108.94 s extracting features, 100.59 s matching and 253.77 s mapping. Locally, its full per-component ordinal lists, nine unregistered ordinals, intrinsics and timings are in `.capture/solve/IMG_2053/run-312e86dfaabc/report.json`. The source SHA-256 is `96de2e1196f0481935f5e3a6a25ce5a4de4b5b2032011ca710d0e7423428b635`.

Proxy parity is exact against the committed decoder (`tools/track/decode.py`). On each walk all ordinals, integer timestamps, times, sharpness scores, p10 flags, thumbnail pixels and quality-95 JPEG bytes matched. SHA-256 of the ordered JPEG bytes was `b1acb79a97e624e3004498f083455d16a9c3d0913bb2c06163d8790118b48cfd` for IMG_2053 (1,877 frames) and `b2b0829ed2e47a29b46c59bf0b8233e4157ba804d91832469452d988bc482e1e` for IMG_2052 (2,042). IMG_2039's portrait check yielded 508 upright 1080×1920 proxies.
