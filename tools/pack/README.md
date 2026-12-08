# Clash-safe packing for De Kat

From the project root, run `node tools/pack/pack.mjs <input.glb> <output.glb>` with the app dependencies installed. One pack runs at a time across every checkout of the repository (`tools/pack/lock.mjs`); the asset step takes the same lock and hands it down. It atomically replaces the destination only after the candidate passes. A failed pack returns a nonzero exit code and preserves any previous destination.

## How the pack is selected

The search keeps named nodes, materials and extras with gltfpack 1.3.0. It compares the following position and meshopt settings using the preview server’s level-9 gzip size. Raw GLB size breaks ties.

- Whole-scene integer, normalized and floating-point positions at every supported precision from 1 to 16 bits, plus unquantized attributes.
- For rigid meshes with ordinary float positions, another integer and normalized search with each mesh scaled into its own grid. The reversible power-of-two scale is applied to a mesh-only child.
- Both compression levels (`-c` and `-cc`) and both bitstream formats (`-ce ext` and `-ce khr`). The `-cz` preset uses the high-compression KHR combination.

The packer preserves source node identity, hierarchy, transforms and extras. gltfpack shortens decimal transforms, so the packer checks their float32 equivalence and restores the original JSON numbers. The app’s loader decodes each shortlisted candidate. For every scene, source node and material, each nondegenerate triangle must match one source triangle, including winding. No corner may move farther than half the diagonal of a cell on the legacy 16-bit grid. The clash checker must also recognize the same mesh and closed-mesh counts for each part and material.

The full `app/tools/clash/check.mjs` must exit 0 on the exact bytes selected for output. It receives the input snapshot via `--reference` for its source comparison. All four gear clearances must be finite and positive, and every camera must have a finite passing clearance. This catches the one-bit result that collapsed the mill yet received a zero-clash report with infinite gear clearances. Negative candidates use `--no-stills` and a private report directory. The gate uses its full motion sampling.

## Asset-step handoff

In the checked mill’s asset path, replace the old gltfpack invocation and unchecked-copy fallback with this call. Let its error fail the build. Invalidate the legacy mtime cache when enabling it so an existing unchecked packed asset gets rebuilt.

```js
execFileSync(process.execPath, [join(app, "../tools/pack/pack.mjs"), a, b], { stdio: "inherit" });
```

## Measured on the November 30 grey mill

Source SHA-256 `9392e474aeeb4c6bafbab3339037950ad0eca656aa77fe5857bcdd229e53bcbf`. Of 324 distinct candidates, 280 were smaller by gzip and failed validation. The first passing profile used the scene’s floating-point positions with `-kn -km -ke -cc -ce ext -vpf -vp 13`.

| Grey mill | GLB bytes | Gzip bytes, level 9 |
|---|---:|---:|
| Brief’s earlier baseline, approximate | 320,000 | 107,000 |
| Same source, legacy integer pack `79b60b18` | 560,224 | 167,552 |
| Smallest verified pack `3575a1fd` | 706,564 | 209,917 |

The verified download is 42,365 bytes larger than the legacy pack of this source (+25.3%), or approximately 103 kB larger than the brief’s earlier baseline. Its SHA-256 is `3575a1fdeb118aaaca1f1fd5d74f05685c300e18324f94ff0bcc8bec0932f062`.

The full gate measured zero static and motion clashes across 1,525 states, positive clearances on all four gear pairs, and 12 passing camera tracks. Brake-wheel/wallower clearance was 1.169 mm. All 83 named nodes retained identical extras, parent and transform values. The pack matched all 69,895 nondegenerate triangles to the source with a 2.385 mm corner-displacement budget. The clash analysis retained 138 meshes, including 116 closed meshes.
