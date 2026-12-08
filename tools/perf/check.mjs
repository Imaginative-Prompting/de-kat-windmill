#!/usr/bin/env node
/**
 * WP-29 Phone Budget Gate (`node tools/perf/check.mjs <dist dir>`).
 *
 * Measures, for a built release directory:
 *  1. Static per-track visibility (triangles & draw calls in view across the full rail at
 *     390x844 portrait FOV, using app/src/tour/tour-camera.ts + baked tracks.json).
 *  2. Release, KTX2, lightmap, and estimated phone GPU texture residency (ASTC 4x4 + mips,
 *     HDRI background + PMREM CubeUV, shadow map, embedded GLB textures), keeping staged
 *     bake assets (app/public/bake/) visible in inventory and counting them as shipped only
 *     when present in `<dist dir>/bake/`.
 *  3. Cold download bytes and per-track live WebGL draw calls, triangles, raw rAF intervals,
 *     optional WebGL2 GPU timer queries, JS heap, and actual framebuffer dimensions in quiet
 *     WebKit (390x844 @3x touch) — and optionally Chrome for Testing — via
 *     `../08-lexicommons/app/scripts/quiet-browser.mjs`.
 *  4. Compares every gated metric against `tools/perf/budget.json` (inclusive ceilings,
 *     decimal MB), writes `review/perf/report.md` (worst track first) + JSON, and exits 1
 *     on any breach.
 *
 * Run browser checks through gpu.py (`--kind parallel`):
 *   python3 ../pipelines/lyric-video/tools/gpu.py run \
 *     --kind parallel --who the bake --label "windmill wp29 perf check" -- \
 *     node tools/perf/check.mjs local/release/current
 */

import { createHash } from "node:crypto";
import { createServer } from "node:http";
import { brotliCompressSync, constants as zlibConstants, gzipSync } from "node:zlib";
import { checkOpeningRoutes } from "./opening-integrity.mjs";
import { GZIP, acceptsGzip, gzipBody } from "../serve/encoding.mjs";
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  realpathSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { basename, dirname, extname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  Box3,
  Frustum,
  Matrix4,
  PerspectiveCamera,
  Quaternion,
  Vector3,
} from "../../app/node_modules/three/build/three.module.js";
import { TourCamera, defaultFov, effectiveFov } from "../../app/src/tour/tour-camera.ts";
import { quietBrowser } from "../browser.mjs";
import { openingWitnesses } from "./opening-witnesses.mjs";

const { chromium, webkit } = await quietBrowser();

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, "..", "..");
const MB = 1_000_000; // Decimal MB (per tools/perf/STATE.md)

// ── CLI parsing ──────────────────────────────────────────────────────────────────────────────────

function parseArgs(argv) {
  const positional = [];
  const opts = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith("--")) {
      const key = a.slice(2);
      const next = argv[i + 1];
      if (next !== undefined && !next.startsWith("--")) {
        opts[key] = next;
        i++;
      } else {
        opts[key] = "1";
      }
    } else {
      positional.push(a);
    }
  }
  return { positional, opts };
}

const { positional, opts } = parseArgs(process.argv.slice(2));
if (positional.length < 1 || opts.help) {
  console.error(
    "Usage: node tools/perf/check.mjs <dist dir> [--budget tools/perf/budget.json] [--out review/perf] [--label <name>] [--browsers webkit,chromium] [--mbps N] [--rtt N] [--profile phone-slow] [--trace] [--opening-tracks water,runners-open,drive-loop] [--samples 41] [--ride-frames 60] [--static-only | --public-openings-only | --opening-ledger | --packet-timing] [--skip-report]"
  );
  process.exit(2);
}

const distArg = positional[0];
const distResolved = resolve(distArg);
if (!existsSync(distResolved)) {
  console.error(`Error: dist directory does not exist: ${distResolved}`);
  process.exit(2);
}
const distReal = realpathSync(distResolved);
if (!existsSync(join(distReal, "index.html"))) {
  console.error(`Error: no index.html in ${distReal}`);
  process.exit(2);
}

const budgetPath = resolve(opts.budget ?? join(HERE, "budget.json"));
const budget = JSON.parse(readFileSync(budgetPath, "utf8"));
const outDir = resolve(opts.out ?? join(REPO_ROOT, "review", "perf"));
const label = opts.label ?? basename(distArg.replace(/\/+$/, ""));
const browsers = opts["static-only"]
  ? []
  : (opts.browsers ?? "webkit,chromium")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
const staticSamples = Math.max(5, Number(opts.samples ?? 41));
const rideFrames = Math.max(20, Number(opts["ride-frames"] ?? 60));
// The review measured 188–220 ms RTT via the Miami relay. Explicit --rtt 150 reproduces the earlier calibration.
const PROFILES = { "phone-slow": budget.slowLinkOpening ?? budget.phoneOpening, "phone-cdn": budget.phoneOpening };
if (opts.profile && !PROFILES[opts.profile]) { console.error(`Error: unknown --profile ${opts.profile} (known: ${Object.keys(PROFILES).join(", ")})`); process.exit(2); }
const profile = opts.profile ? PROFILES[opts.profile] : null;
const throttleMbps =
  opts.mbps !== undefined ? Math.max(0, Number(opts.mbps)) : Number(profile?.mbps ?? budget.openingBandwidthMbps ?? 20);
const rttMs = (opts.rtt ?? opts["rtt-ms"]) !== undefined ? Math.max(0, Number(opts.rtt ?? opts["rtt-ms"])) : Number(profile?.rttMs ?? budget.openingRttMs ?? 0);
if (!Number.isFinite(rttMs) || !Number.isFinite(throttleMbps)) throw new Error("Invalid network profile");
const openingTracks = opts["opening-tracks"]
  ? opts["opening-tracks"]
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean)
  : Array.isArray(budget.openingTracks) && budget.openingTracks.length
  ? budget.openingTracks
  : ["water", "runners-open", "drive-loop"];
const skipReport = Boolean(opts["skip-report"]);

// ── File & KTX2 / HDRI / GLB parsers ─────────────────────────────────────────────────────────────

function walkFiles(dir, base = dir, acc = []) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      walkFiles(full, base, acc);
    } else if (entry.isFile()) {
      const st = statSync(full);
      acc.push({
        rel: relative(base, full).replace(/\\/g, "/"),
        full,
        bytes: st.size,
      });
    }
  }
  return acc;
}

const KTX2_MAGIC = Buffer.from([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);

function parseKtx2Header(filePath) {
  const buf = readFileSync(filePath);
  if (buf.length < 80 || !buf.subarray(0, 12).equals(KTX2_MAGIC)) {
    throw new Error(`Invalid KTX2 file: ${filePath}`);
  }
  const vkFormat = buf.readUInt32LE(12);
  const pixelWidth = buf.readUInt32LE(20);
  const pixelHeight = Math.max(1, buf.readUInt32LE(24));
  const pixelDepth = Math.max(1, buf.readUInt32LE(28));
  const layerCount = Math.max(1, buf.readUInt32LE(32));
  const faceCount = Math.max(1, buf.readUInt32LE(36));
  const levelCount = Math.max(1, buf.readUInt32LE(40));
  const supercompression = buf.readUInt32LE(44);
  const dfdOffset = buf.readUInt32LE(48);
  const dfdLength = buf.readUInt32LE(52);

  let colorModel = null;
  let transferFunction = null;
  if (dfdOffset > 0 && dfdOffset + 16 <= buf.length && dfdLength >= 16) {
    colorModel = buf.readUInt8(dfdOffset + 12);
    transferFunction = buf.readUInt8(dfdOffset + 14);
  }
  const basisKind =
    colorModel === 163
      ? "ETC1S"
      : colorModel === 166
      ? "UASTC"
      : vkFormat === 0
      ? `basis(${colorModel ?? "?"})`
      : `vkFormat(${vkFormat})`;

  const blockDim = budget.device.blockDim ?? 4;
  const bytesPerBlock = budget.device.bytesPerBlock ?? 16;

  let astcBytes = 0;
  let rgba8Bytes = 0;
  for (let lvl = 0; lvl < levelCount; lvl++) {
    const w = Math.max(1, pixelWidth >> lvl);
    const h = Math.max(1, pixelHeight >> lvl);
    const d = Math.max(1, pixelDepth >> lvl);
    const blocksX = Math.ceil(w / blockDim);
    const blocksY = Math.ceil(h / blockDim);
    astcBytes += blocksX * blocksY * bytesPerBlock * d * layerCount * faceCount;
    rgba8Bytes += w * h * 4 * d * layerCount * faceCount;
  }

  return {
    fileBytes: buf.length,
    width: pixelWidth,
    height: pixelHeight,
    levels: levelCount,
    basisKind,
    supercompression,
    srgb: transferFunction === 2,
    vramAstcBytes: astcBytes,
    vramRgba8Bytes: rgba8Bytes,
  };
}

function parseHdrDimensions(filePath) {
  const buf = readFileSync(filePath);
  const head = buf.subarray(0, Math.min(4096, buf.length)).toString("latin1");
  const m = head.match(/[-+]Y\s+(\d+)\s+[-+]X\s+(\d+)/);
  if (!m) return { width: 1024, height: 512, fileBytes: buf.length, parsed: false };
  return {
    width: Number(m[2]),
    height: Number(m[1]),
    fileBytes: buf.length,
    parsed: true,
  };
}

function parseImageSizeFromBuffer(buf, mimeType) {
  if (mimeType === "image/png" || (buf.length >= 24 && buf[0] === 0x89 && buf[1] === 0x50)) {
    return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) };
  }
  if (mimeType === "image/jpeg" || (buf.length >= 4 && buf[0] === 0xff && buf[1] === 0xd8)) {
    let i = 2;
    while (i + 9 < buf.length) {
      if (buf[i] !== 0xff) {
        i++;
        continue;
      }
      const marker = buf[i + 1];
      const len = buf.readUInt16BE(i + 2);
      if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
        return { height: buf.readUInt16BE(i + 5), width: buf.readUInt16BE(i + 7) };
      }
      i += 2 + len;
    }
  }
  return null;
}

function parseGlb(filePath) {
  const buf = readFileSync(filePath);
  if (buf.length < 20 || buf.toString("ascii", 0, 4) !== "glTF") {
    throw new Error(`Invalid GLB: ${filePath}`);
  }
  const jsonLen = buf.readUInt32LE(12);
  const gltf = JSON.parse(buf.subarray(20, 20 + jsonLen).toString("utf8"));
  let binChunk = Buffer.alloc(0);
  const binOff = 20 + jsonLen;
  if (binOff + 8 <= buf.length && buf.toString("ascii", binOff + 4, binOff + 8) === "BIN\0") {
    const binLen = buf.readUInt32LE(binOff);
    binChunk = buf.subarray(binOff + 8, binOff + 8 + binLen);
  }
  const sha256 = createHash("sha256").update(buf).digest("hex");
  return { gltf, binChunk, fileBytes: buf.length, sha256 };
}

function componentNormScale(componentType) {
  switch (componentType) {
    case 5120: return 127;    // BYTE
    case 5121: return 255;    // UNSIGNED_BYTE
    case 5122: return 32767;  // SHORT
    case 5123: return 65535;  // UNSIGNED_SHORT
    default: return 1;
  }
}

function buildStaticScene(glbInfo) {
  const { gltf, binChunk } = glbInfo;
  const nodes = gltf.nodes ?? [];
  const meshes = gltf.meshes ?? [];
  const accessors = gltf.accessors ?? [];

  const localMatrices = nodes.map((n) => {
    const m = new Matrix4();
    if (n.matrix) {
      m.fromArray(n.matrix);
    } else {
      const t = n.translation ? new Vector3(...n.translation) : new Vector3(0, 0, 0);
      const q = n.rotation ? new Quaternion(...n.rotation) : new Quaternion();
      const s = n.scale ? new Vector3(...n.scale) : new Vector3(1, 1, 1);
      m.compose(t, q, s);
    }
    return m;
  });

  const worldMatrices = new Array(nodes.length);
  const parentOf = new Array(nodes.length).fill(-1);
  nodes.forEach((n, idx) => {
    for (const c of n.children ?? []) parentOf[c] = idx;
  });

  const sceneIdx = gltf.scene ?? 0;
  const roots = gltf.scenes?.[sceneIdx]?.nodes ?? nodes.map((_, i) => i).filter((i) => parentOf[i] === -1);

  function computeWorld(idx, parentMat) {
    const wm = parentMat ? parentMat.clone().multiply(localMatrices[idx]) : localMatrices[idx].clone();
    worldMatrices[idx] = wm;
    for (const c of nodes[idx].children ?? []) computeWorld(c, wm);
  }
  for (const r of roots) computeWorld(r, null);

  const SHAFTS = new Set(["part:windshaft", "part:upright-shaft", "part:spindle-n", "part:spindle-s", "part:camshaft"]);
  const HINGES = new Set(["part:brake-lever", "part:wervelbalk-n", "part:wervelbalk-s"]);
  const CAP_ATTACHED = new Set(["part:tail", "part:winding-wheel"]);

  let capIdx = -1;
  const moverIndices = new Set();
  for (let ni = 0; ni < nodes.length; ni++) {
    const n = nodes[ni];
    const nm = n.name ?? "";
    if (nm === "part:cap") {
      capIdx = ni;
      moverIndices.add(ni);
    } else if (
      SHAFTS.has(nm) ||
      /^part:runner-([ns])-(\d+)$/.test(nm) ||
      /^part:chisel-(\d+)$/.test(nm) ||
      (HINGES.has(nm) && Number.isFinite(Number(n.extras?.swing_deg)))
    ) {
      moverIndices.add(ni);
    }
  }

  function nearestMoverId(ni) {
    for (let p = ni; p !== -1; p = parentOf[p]) {
      if (moverIndices.has(p)) return `node:${p}:${nodes[p]?.name ?? ""}`;
      if (capIdx !== -1 && CAP_ATTACHED.has(nodes[p]?.name ?? "")) return `node:${capIdx}:part:cap`;
    }
    return "root";
  }

  let capMatrix = new Matrix4();
  const primitives = [];
  const batchGroups = new Map();
  const materials = gltf.materials ?? [];
  let totalTriangles = 0;

  for (let ni = 0; ni < nodes.length; ni++) {
    const n = nodes[ni];
    const wm = worldMatrices[ni] ?? localMatrices[ni];
    if (n.name === "part:cap") capMatrix = wm.clone();
    if (n.mesh === undefined) continue;
    const mesh = meshes[n.mesh];
    if (!mesh) continue;

    // Climb ancestors for semantic part name
    let partName = n.name ?? mesh.name ?? `node_${ni}`;
    for (let p = ni; p !== -1; p = parentOf[p]) {
      const nm = nodes[p]?.name ?? "";
      if (nm.startsWith("part:")) {
        partName = nm;
        break;
      }
    }
    const moverKey = nearestMoverId(ni);

    for (let pi = 0; pi < (mesh.primitives?.length ?? 0); pi++) {
      const pr = mesh.primitives[pi];
      const posAcc = accessors[pr.attributes?.POSITION];
      if (!posAcc) continue;
      const mode = pr.mode ?? 4; // 4 = TRIANGLES
      let tris = 0;
      if (mode === 4) {
        const count = pr.indices !== undefined ? accessors[pr.indices].count : posAcc.count;
        tris = Math.floor(count / 3);
      }
      totalTriangles += tris;

      let worldBox = null;
      if (posAcc.min && posAcc.max) {
        const denom = posAcc.normalized ? componentNormScale(posAcc.componentType) : 1;
        const mn = posAcc.min.map((v) => v / denom);
        const mx = posAcc.max.map((v) => v / denom);
        const box = new Box3();
        const corner = new Vector3();
        for (let ix = 0; ix < 2; ix++) {
          for (let iy = 0; iy < 2; iy++) {
            for (let iz = 0; iz < 2; iz++) {
              corner.set(ix ? mx[0] : mn[0], iy ? mx[1] : mn[1], iz ? mx[2] : mn[2]).applyMatrix4(wm);
              box.expandByPoint(corner);
            }
          }
        }
        worldBox = box;
      }
      primitives.push({ partName, tris, worldBox });

      // Mirror app/src/render/batch.ts: merge visible primitives per (nearest moving node, material, vertex attrs)
      const mat = pr.material !== undefined ? materials[pr.material] : null;
      const lib = mat?.extras?.library;
      const hasUv0 = pr.attributes?.TEXCOORD_0 !== undefined;
      const matKey =
        lib?.material && lib?.variant
          ? `lib:${lib.material}/${lib.variant}/${mat.doubleSided ? 2 : 1}/${hasUv0 ? "uv" : "tri"}`
          : `mat:${pr.material ?? "none"}`;
      const attrSig = ["POSITION", "NORMAL", "TEXCOORD_0", "TEXCOORD_1"]
        .filter((a) => pr.attributes?.[a] !== undefined)
        .join(",");
      const gKey = `${moverKey}|${matKey}|${attrSig}`;
      let g = batchGroups.get(gKey);
      if (!g) {
        g = { partName: moverKey === "root" ? `batch:${matKey}` : `${moverKey}:${matKey}`, tris: 0, worldBox: null, count: 0 };
        batchGroups.set(gKey, g);
      }
      g.tris += tris;
      g.count++;
      if (worldBox) {
        if (!g.worldBox) g.worldBox = worldBox.clone();
        else g.worldBox.union(worldBox);
      }
    }
  }
  const batchedPrimitives = [...batchGroups.values()];

  // Embedded GLB textures
  const embeddedImages = [];
  for (let i = 0; i < (gltf.images ?? []).length; i++) {
    const img = gltf.images[i];
    let size = null;
    let fileBytes = 0;
    if (img.bufferView !== undefined && gltf.bufferViews?.[img.bufferView]) {
      const bv = gltf.bufferViews[img.bufferView];
      const off = bv.byteOffset ?? 0;
      const sub = binChunk.subarray(off, off + bv.byteLength);
      fileBytes = bv.byteLength;
      size = parseImageSizeFromBuffer(sub, img.mimeType);
    }
    let vramBytes = 0;
    if (size) {
      // Uncompressed RGBA8 + mipmaps (~1.333x)
      const levels = Math.floor(Math.log2(Math.max(size.width, size.height))) + 1;
      for (let l = 0; l < levels; l++) {
        vramBytes += Math.max(1, size.width >> l) * Math.max(1, size.height >> l) * 4;
      }
    }
    embeddedImages.push({
      name: img.name ?? `glb_image_${i}`,
      mimeType: img.mimeType ?? "unknown",
      width: size?.width ?? null,
      height: size?.height ?? null,
      fileBytes,
      vramBytes,
    });
  }

  return {
    capMatrix,
    primitives,
    batchedPrimitives,
    totalPrimitives: primitives.length,
    batchedDrawGroups: batchedPrimitives.length,
    totalTriangles,
    embeddedImages,
  };
}

// ── Static per-track visibility sampling ─────────────────────────────────────────────────────────

function sampleStaticVisibility(tracks, sceneInfo, device, sampleCount) {
  const aspect = device.viewport.width / device.viewport.height;
  const tour = new TourCamera(tracks, { cap: () => sceneInfo.capMatrix }, () => false);
  tour.aspect = aspect;

  const cam = new PerspectiveCamera(60, aspect, 0.05, 500);
  const projScreen = new Matrix4();
  const frustum = new Frustum();
  const drawItems = sceneInfo.batchedPrimitives ?? sceneInfo.primitives;

  const perTrack = [];
  for (const track of tracks) {
    let peakCalls = 0;
    let sumCalls = 0;
    let peakTris = 0;
    let sumTris = 0;
    let worstCallsU = 0;
    let worstTrisU = 0;

    for (let i = 0; i < sampleCount; i++) {
      const u = sampleCount === 1 ? track.start : i / (sampleCount - 1);
      const pose = tour.designedPose(track.id, u);
      cam.position.copy(pose.position);
      cam.quaternion.copy(pose.quaternion);
      cam.fov = effectiveFov(pose.fov ?? defaultFov(track), aspect, track.portrait);
      cam.near = track.near ?? 0.05;
      cam.far = 500;
      cam.updateProjectionMatrix();
      cam.updateMatrixWorld(true);
      cam.matrixWorldInverse.copy(cam.matrixWorld).invert();
      projScreen.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
      frustum.setFromProjectionMatrix(projScreen);

      let calls = 0;
      let tris = 0;
      for (const pr of drawItems) {
        if (!pr.worldBox || frustum.intersectsBox(pr.worldBox)) {
          calls++;
          tris += pr.tris;
        }
      }
      sumCalls += calls;
      sumTris += tris;
      if (calls > peakCalls) {
        peakCalls = calls;
        worstCallsU = Number(u.toFixed(3));
      }
      if (tris > peakTris) {
        peakTris = tris;
        worstTrisU = Number(u.toFixed(3));
      }
    }

    perTrack.push({
      id: track.id,
      section: track.section,
      label: track.label,
      kind: track.kind,
      frame: track.frame ?? "world",
      portrait: track.portrait ?? "width",
      near: track.near ?? 0.05,
      effectiveFovDeg: Number(effectiveFov(defaultFov(track), aspect, track.portrait).toFixed(2)),
      samples: sampleCount,
      peakDrawCalls: peakCalls,
      meanDrawCalls: Number((sumCalls / sampleCount).toFixed(1)),
      worstCallsU,
      peakTriangles: peakTris,
      meanTriangles: Math.round(sumTris / sampleCount),
      worstTrisU,
    });
  }

  return perTrack;
}

// ── Release & texture / lightmap inventory ───────────────────────────────────────────────────────

function inspectBakeDir(bakeDir, shipped) {
  const indexPath = join(bakeDir, "index.json");
  if (!existsSync(indexPath)) {
    return { shipped, present: false, areas: [], phoneDiskBytes: 0, phoneLightmapKtx2Bytes: 0, phoneVramAstcBytes: 0, desktopDiskBytes: 0 };
  }
  const index = JSON.parse(readFileSync(indexPath, "utf8"));
  const areas = [];
  let phoneDiskBytes = statSync(indexPath).size;
  let phoneLightmapKtx2Bytes = 0;
  let phoneVramAstcBytes = 0;
  let desktopDiskBytes = 0;

  const rawAreas = index.areas ?? {};
  const areaEntries = Array.isArray(rawAreas)
    ? rawAreas.map((a) => [a.area, a])
    : Object.entries(rawAreas);

  for (const [areaName, a] of areaEntries) {
    const manifestRel = (a.manifest ?? `${areaName}/manifest.json`).replace(/^\/?bake\//, "");
    const manifestPath = join(bakeDir, manifestRel);
    const manifest = existsSync(manifestPath) ? JSON.parse(readFileSync(manifestPath, "utf8")) : null;
    const areaDir = dirname(manifestPath);
    const lm1kFile = manifest?.lightmap?.phone_1k?.file ?? "lightmap_1k.ktx2";
    const lm2kFile = manifest?.lightmap?.desktop_2k?.file ?? "lightmap_2k.ktx2";
    const probesFile = manifest?.probes?.file ?? "probes.json";
    const lm1kPath = join(areaDir, basename(lm1kFile));
    const lm2kPath = join(areaDir, basename(lm2kFile));
    const probesPath = join(areaDir, basename(probesFile));

    const lm1k = existsSync(lm1kPath) ? parseKtx2Header(lm1kPath) : null;
    const lm2kSize = existsSync(lm2kPath) ? statSync(lm2kPath).size : 0;
    const probesSize = existsSync(probesPath) ? statSync(probesPath).size : 0;
    const manifestSize = existsSync(manifestPath) ? statSync(manifestPath).size : 0;

    const areaPhoneDisk = (lm1k?.fileBytes ?? 0) + probesSize + manifestSize;
    phoneDiskBytes += areaPhoneDisk;
    phoneLightmapKtx2Bytes += lm1k?.fileBytes ?? 0;
    phoneVramAstcBytes += lm1k?.vramAstcBytes ?? 0;
    desktopDiskBytes += lm2kSize;

    areas.push({
      area: areaName,
      anchor: a.anchor ?? manifest?.anchor ?? "unknown",
      phone1kExists: Boolean(lm1k),
      phone1kFileBytes: lm1k?.fileBytes ?? 0,
      phone1kDims: lm1k ? `${lm1k.width}x${lm1k.height} (${lm1k.levels} mips, ${lm1k.basisKind})` : "missing",
      phone1kVramAstcBytes: lm1k?.vramAstcBytes ?? 0,
      probesBytes: probesSize,
      manifestBytes: manifestSize,
      areaPhoneDiskBytes: areaPhoneDisk,
      desktop2kFileBytes: lm2kSize,
    });
  }

  return {
    shipped,
    present: true,
    areas,
    phoneDiskBytes,
    phoneLightmapKtx2Bytes,
    phoneVramAstcBytes,
    desktopDiskBytes,
  };
}

function inspectRelease(distDir) {
  const allFiles = walkFiles(distDir);
  const totalReleaseBytes = allFiles.reduce((s, f) => s + f.bytes, 0);

  // Locate default GLB & tracks
  const modelsIndexPath = join(distDir, "models", "index.json");
  let modelName = "mill-grey.glb";
  if (existsSync(modelsIndexPath)) {
    const idx = JSON.parse(readFileSync(modelsIndexPath, "utf8"));
    modelName = idx.default ?? (Array.isArray(idx.models) ? idx.models[0] : modelName);
  }
  const glbPath = join(distDir, "models", modelName);
  if (!existsSync(glbPath)) {
    throw new Error(`Default model not found: ${glbPath}`);
  }
  const glbInfo = parseGlb(glbPath);
  const tracksPath = glbPath.replace(/\.glb$/i, ".tracks.json");
  if (!existsSync(tracksPath)) {
    throw new Error(`Baked tracks JSON not found: ${tracksPath}`);
  }
  const tracksDoc = JSON.parse(readFileSync(tracksPath, "utf8"));
  const tracksShaMatch = tracksDoc.sha256 === glbInfo.sha256;
  if(!tracksShaMatch && existsSync(join(distDir,"openings")))throw new Error("Opening tracks are stale for this model");
  checkOpeningRoutes(distDir,tracksDoc.tracks,glbInfo.sha256);

  // Material KTX2 textures: prefer phone+preview tier when present (matches phone gate), else textures/
  const hasPhoneTier = allFiles.some((f) => f.rel.startsWith("textures-phone/") && f.rel.endsWith(".ktx2"));
  const materialKtx2 = [];
  for (const f of allFiles) {
    const isPhoneMat = hasPhoneTier
      ? (f.rel.startsWith("textures-phone/") || f.rel.startsWith("textures-preview/")) && f.rel.endsWith(".ktx2")
      : f.rel.startsWith("textures/") && f.rel.endsWith(".ktx2");
    if (isPhoneMat) {
      const info = parseKtx2Header(f.full);
      materialKtx2.push({ rel: f.rel, ...info });
    }
  }
  const materialKtx2FileBytes = materialKtx2.reduce((s, t) => s + t.fileBytes, 0);
  const materialKtx2VramAstcBytes = materialKtx2.reduce((s, t) => s + t.vramAstcBytes, 0);
  const materialKtx2VramRgba8Bytes = materialKtx2.reduce((s, t) => s + t.vramRgba8Bytes, 0);

  // Shipped bake vs staged bake
  const shippedBakeDir = join(distDir, "bake");
  const stagedBakeDir = join(REPO_ROOT, "app", "public", "bake");
  const shippedBake = inspectBakeDir(shippedBakeDir, true);
  const stagedBake = shippedBake.present ? null : inspectBakeDir(stagedBakeDir, false);

  // Environment HDRI & shadow map estimation from env/lighting.json
  let envInfo = {
    present: false,
    hdriFile: null,
    hdriFileBytes: 0,
    hdriDims: null,
    hdriVramBytes: 0,
    pmremVramBytes: 0,
    shadowMapEnabled: false,
    shadowMapVramBytes: 0,
  };
  const lightingPath = join(distDir, "env", "lighting.json");
  if (existsSync(lightingPath)) {
    const doc = JSON.parse(readFileSync(lightingPath, "utf8"));
    const preset = (doc.presets ?? []).find((p) => p.id === doc.default_preset) ?? doc.presets?.[0];
    const t = preset?.threejs;
    const hdriRel = t?.hdri_url?.replace(/^\//, "");
    const hdriFull = hdriRel ? join(distDir, hdriRel) : null;
    if (hdriFull && existsSync(hdriFull)) {
      const h = parseHdrDimensions(hdriFull);
      // environment.ts keeps equirect HalfFloat RGBA16F (8 B/texel) as scene.background
      // AND PMREMGenerator CubeUV HalfFloat RGBA16F (768x1024x8 = 6,291,456 B) as scene.environment
      const hdriVram = h.width * h.height * 8;
      const pmremVram = 768 * 1024 * 8;
      const shadowOn = Boolean(t?.sun?.castShadow);
      const shadowVram = shadowOn ? 1024 * 1024 * 4 : 0; // phone 1024x1024 depth/shadow target
      envInfo = {
        present: true,
        preset: preset.id,
        hdriFile: hdriRel,
        hdriFileBytes: h.fileBytes,
        hdriDims: `${h.width}x${h.height}`,
        hdriVramBytes: hdriVram,
        pmremVramBytes: pmremVram,
        shadowMapEnabled: shadowOn,
        shadowMapVramBytes: shadowVram,
      };
    }
  } else {
    // createView() still creates a small RoomEnvironment PMREM (768x1024x8 = 6.29 MB)
    envInfo.pmremVramBytes = 768 * 1024 * 8;
  }

  const sceneInfo = buildStaticScene(glbInfo);
  const embeddedVramBytes = sceneInfo.embeddedImages.reduce((s, im) => s + im.vramBytes, 0);

  const shippedKtx2FileBytes = materialKtx2FileBytes + (shippedBake.present ? shippedBake.phoneLightmapKtx2Bytes : 0);
  const residentTextureMemoryBytes =
    materialKtx2VramAstcBytes +
    (shippedBake.present ? shippedBake.phoneVramAstcBytes : 0) +
    envInfo.hdriVramBytes +
    envInfo.pmremVramBytes +
    envInfo.shadowMapVramBytes +
    embeddedVramBytes;

  // Ship manifest check
  let shipManifestBytes = 0;
  let shipManifestCount = 0;
  const shipPath = join(distDir, "textures", "ship.json");
  if (existsSync(shipPath)) {
    const ship = JSON.parse(readFileSync(shipPath, "utf8"));
    for (const rel of ship.files ?? []) {
      const p = join(distDir, rel);
      if (existsSync(p)) {
        shipManifestBytes += statSync(p).size;
        shipManifestCount++;
      }
    }
  }

  return {
    distDir,
    totalFiles: allFiles.length,
    totalReleaseBytes,
    model: {
      name: modelName,
      fileBytes: glbInfo.fileBytes,
      sha256: glbInfo.sha256,
      tracksFile: basename(tracksPath),
      tracksShaMatch,
      trackCount: tracksDoc.tracks.length,
      totalPrimitives: sceneInfo.totalPrimitives,
      batchedDrawGroups: sceneInfo.batchedDrawGroups,
      totalTriangles: sceneInfo.totalTriangles,
      extensionsUsed: glbInfo.gltf.extensionsUsed ?? [],
      embeddedImages: sceneInfo.embeddedImages,
    },
    tracks: tracksDoc.tracks,
    sceneInfo,
    textures: {
      materialKtx2Count: materialKtx2.length,
      materialKtx2FileBytes,
      materialKtx2VramAstcBytes,
      materialKtx2VramRgba8Bytes,
      shipManifestCount,
      shipManifestBytes,
      shippedKtx2FileBytes,
    },
    bake: {
      shipped: shippedBake,
      staged: stagedBake,
    },
    env: envInfo,
    residentTextureMemoryBytes,
  };
}

// ── Local static server with cold-load byte ledger ───────────────────────────────────────────────

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".glb": "model/gltf-binary",
  ".ktx2": "image/ktx2",
  ".hdr": "application/octet-stream",
  ".exr": "application/octet-stream",
  ".wasm": "application/wasm",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".svg": "image/svg+xml",
};

function categorizePath(p) {
  if (p.startsWith("/textures-phone/")) return "textures-phone";
  if (p.startsWith("/textures-preview/")) return "textures-preview";
  if (p.startsWith("/textures/")) return "textures";
  if (p.startsWith("/bake/")) return "bake";
  if (p.startsWith("/models/")) return "models";
  if (p.startsWith("/env/")) return "env";
  if (p.startsWith("/basis/")) return "basis";
  if (p.startsWith("/assets/") || p === "/" || p.endsWith(".html") || p.endsWith(".js") || p.endsWith(".css")) {
    return "app";
  }
  return "other";
}

const sleepMs = (ms) => new Promise((r) => setTimeout(r, ms));

async function startStaticServer(rootDir, mbps = 0, rtt = 0, encodingProfile) {
  let activeLedger = null;
  const encodingCache = new Map();
  const edge = encodingProfile === "cloudflare";
  function encodingFor(ext, header, file) {
    if (edge && ext === ".bin" && /\/openings\/[^/]+\/[^/]+\/scene-[a-f0-9]+\.bin$/.test(file) && existsSync(file+".br")) return "br";
    if (edge && ext === ".html") return "identity";
    // The local HTTP connection stands in for the phone's HTTPS session to the edge.
    if (edge && [".js", ".mjs", ".css"].includes(ext)) return "br";
    return GZIP.has(ext) && acceptsGzip(header) ? "gzip" : "identity";
  }
  function encodedBody(file, encoding) {
    if (encoding === "identity") return readFileSync(file);
    if (!encodingCache.has(file)) {
      const raw = readFileSync(file);
      const body = encoding === "br" && file.endsWith(".bin") ? readFileSync(file+".br") : encoding === "br"
        ? brotliCompressSync(raw, { params: { [zlibConstants.BROTLI_PARAM_QUALITY]: 5 } })
        : edge && /\.(glb|bin)$/.test(file) ? gzipSync(raw) : gzipBody(raw);
      encodingCache.set(file, body);
    }
    return encodingCache.get(file);
  }
  // Shared chunked link cap (matches app/tools/loading.mjs) for realistic concurrent HTTP pacing
  const bytesPerMs = mbps > 0 ? (mbps * 1_000_000) / 8 / 1000 : 0;
  let link = { freeAt: 0, transfers: [] };

  async function sendBody(res, buf, transfer, current) {
    if (!bytesPerMs) {
      if (!res.destroyed && !res.writableEnded) { res.end(buf); transfer.chunks.push([Date.now(), buf.length]); }
      return true;
    }
    for (let i = 0; i < buf.length; i += 16384) {
      if (res.destroyed || res.writableEnded) return false;
      const chunk = buf.subarray(i, i + 16384);
      const now = performance.now();
      current.freeAt = Math.max(current.freeAt, now) + chunk.length / bytesPerMs;
      await sleepMs(current.freeAt - now);
      if (res.destroyed || res.writableEnded) return false;
      res.write(chunk);
      transfer.chunks.push([Date.now(), chunk.length]);
    }
    if (!res.destroyed && !res.writableEnded) {
      res.end();
      return true;
    }
    return false;
  }

  const server = createServer(async (req, res) => {
    const startedAt = Date.now();
    const myLedger = activeLedger, current = link;
    // The round trip before the first byte (rtt ms): one per request, and one more for the handshake on a fresh
    // connection (WebKit opens ~6 per host). With ~430 requests a load, this is much of a slow link's wait.
    const fresh = !req.socket.__perfSeen;
    req.socket.__perfSeen = true;
    if (rtt > 0) {
      await sleepMs(rtt * (fresh ? 2 : 1));
    }
    const pathname = decodeURIComponent(new URL(req.url, "http://127.0.0.1").pathname);
    const rel = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
    const full = resolve(rootDir, rel);
    if (!full.startsWith(rootDir) || !existsSync(full) || !statSync(full).isFile()) {
      res.writeHead(404);
      res.end();
      return;
    }
    // Count encoded response bytes on the shared link for the selected deployment profile.
    const rawSize = statSync(full).size;
    const encoding = encodingFor(extname(full).toLowerCase(), req.headers["accept-encoding"], full);
    const buf = encodedBody(full, encoding);
    const size = buf.length;
    res.writeHead(200, {
      "content-type": MIME[extname(full).toLowerCase()] ?? "application/octet-stream",
      "content-length": size,
      "cache-control": "no-store",
      ...(encoding === "identity" ? {} : { "content-encoding": encoding }),
    });
    if (req.method === "HEAD") {
      res.end();
      return;
    }
    const transfer = { path: pathname, chunks: [], startedAt, fresh, size, rawSize, encoding };
    current.transfers.push(transfer);
    try {
      const completed = await sendBody(res, buf, transfer, current);
      if (completed && myLedger) {
        myLedger.push({
          path: pathname,
          category: categorizePath(pathname),
          bytes: size,
          rawBytes: rawSize,
          encoding,
          startedAt,
          finishedAt: Date.now(),
        });
      }
    } catch {
      // Ignore socket aborts when a secondary opening-track context closes early
    }
  });

  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const port = server.address().port;
  return {
    baseUrl: `http://127.0.0.1:${port}/`,
    mbps,
    rtt,
    warmOpening(track) {
      if (!edge) return;
      const html = readFileSync(join(rootDir, "index.html"), "utf8");
      const catalog = /id="opening-routes">([^<]+)<\/script>/.exec(html);
      const packet = catalog && JSON.parse(catalog[1]).tracks[track]?.url;
      const files = readdirSync(join(rootDir, "assets"))
        .filter(name => /\.(m?js|css)$/.test(name)).map(name => join("assets", name));
      if (packet) files.push(packet);
      for (const file of files) {
        const full = join(rootDir,file);
        encodedBody(full, encodingFor(extname(file), "br, gzip",full));
      }
    },
    setLedger(ledger) {
      activeLedger = ledger;
      link = { freeAt: 0, transfers: [] };
    },
    wireAt(epoch, detail = false) {
      const paths = [];
      let bytes = 0, requests = 0;
      for (const transfer of link.transfers) {
        let sent = 0;
        for (const [time, count] of transfer.chunks) if (time <= epoch) sent += count;
        bytes += sent;
        if (sent) {
          requests++;
          if (detail) paths.push({ path: transfer.path, bytes: sent });
        }
      }
      return detail ? { bytes, requests, paths } : { bytes, requests };
    },
    requestLedger(origin, revealEpoch) {
      return link.transfers.map(t => ({
        path:t.path, category:categorizePath(t.path), encoding:t.encoding, freshConnection:t.fresh, rawBytes:t.rawSize, wireBytes:t.size,
        startMs:t.startedAt-origin, firstByteMs:t.chunks.length ? t.chunks[0][0]-origin : null,
        endMs:t.chunks.reduce((n,c)=>n+c[1],0)===t.size && t.chunks.length ? t.chunks.at(-1)[0]-origin : null,
        bytesAtReveal:t.chunks.reduce((n,[ms,bytes])=>n+(ms<=revealEpoch ? bytes : 0),0)
      }));
    },
    close() {
      return new Promise((r) => server.close(() => r()));
    },
  };
}

// ── Quantile helper ──────────────────────────────────────────────────────────────────────────────

function percentile(values, p) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

// ── Live browser ride ────────────────────────────────────────────────────────────────────────────

function summarizeLedgerSlice(ledger, cutoffEpoch) {
  const items =
    cutoffEpoch !== null ? ledger.filter((item) => (item.finishedAt ?? 0) <= cutoffEpoch) : [...ledger];
  const byCategory = {};
  let bytes = 0, rawBytes = 0;
  for (const item of items) {
    bytes += item.bytes;
    rawBytes += item.rawBytes ?? item.bytes;
    byCategory[item.category] = (byCategory[item.category] ?? 0) + item.bytes;
  }
  return {
    bytes,
    rawBytes,
    mb: Number((bytes / MB).toFixed(3)),
    requests: items.length,
    byCategory,
  };
}

async function probeOpeningTrack(browser, baseUrl, setLedger, device, trackId, keepPage = false) {
  const ledger = [];
  setLedger(ledger);
  const context = await browser.newContext({
    viewport: device.viewport,
    deviceScaleFactor: device.deviceScaleFactor,
    hasTouch: device.hasTouch,
    isMobile: device.isMobile,
  });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(`console.error: ${m.text()}`);
  });

  try {
    const navStart = Date.now();
    const url = new URL(baseUrl);
    url.searchParams.set("sound", "off");
    if (!opts.trace || opts["opening-ledger"]) url.searchParams.set("rpm", "6");
    if (trackId) url.searchParams.set("track", trackId);
    await page.goto(url.href, { waitUntil: "domcontentloaded" });
    await page.waitForFunction(() => Boolean(window.__windmill?.stats?.frames > 5), null, { timeout: 60000 });

    // Wait for FIRST TEXTURED VIEW (library.status.firstViewReady / firstViewAt, or terminal state)
    await page
      .waitForFunction(
        () => {
          const W = window.__windmill;
          if (!W) return false;
          const L = W.looks;
          if (!L) return W.stats?.frames > 15;
          if (L.library === "off" && L.lighting === "off") return W.stats?.frames > 15;
          if (L.lighting === "off") return false;
          if (
            W.library?.status?.firstViewReady === true ||
            W.library?.status?.firstViewAt != null ||
            L.firstView === true ||
            L.library === "first view" ||
            L.library === "first-view"
          ) {
            return true;
          }
          if (L.library === "textures" || L.library === "failed" || String(L.library).startsWith("textures (")) {
            return true;
          }
          if (W.library?.status && "firstViewReady" in W.library.status) {
            return false;
          }
          return false;
        },
        null,
        { timeout: 180000, polling: 40 }
      )
      .catch(() => {});

    const fvFallbackNow = Date.now();

    // Wait for FULL DETAIL (first view's materials with their normal maps too: library.status.fullDetailAt)
    await page
      .waitForFunction(
        () => {
          const W = window.__windmill;
          if (!W) return false;
          const L = W.looks;
          if (!L || (L.library === "off" && L.lighting === "off")) return true;
          const st = W.library?.status;
          if (!st || !("fullDetailAt" in st)) return true; // older release without fullDetailAt
          if (st.fullDetailAt != null) return true;
          if (st.phase === "done") return true;
          if (L.library === "textures" || L.library === "failed" || String(L.library).startsWith("textures (")) {
            return true;
          }
          return false;
        },
        null,
        { timeout: 240000, polling: 40 }
      )
      .catch(() => {});

    const fdFallbackNow = Date.now();

    // Release 8 (budget: the review, 1 Dec): the loading screen lifts when the first view is finished
    // (W.loading.revealedAt); phase 2 then brings every map in (W.loading.allReadyAt). Older releases have neither.
    const hasLoading = await page.evaluate(() => Boolean(window.__windmill?.loading));
    if (hasLoading) {
      await page.waitForFunction(() => window.__windmill.loading.phase === "ready", null, { timeout: 300000, polling: 40 }).catch(() => {});
      await page.waitForFunction(() => window.__windmill.loading.allReadyAt != null, null, { timeout: 300000, polling: 40 }).catch(() => {});
    }

    const timingMeta = await page.evaluate(() => {
      const W = window.__windmill;
      const st = W?.library?.status;
      const fvAt = st?.firstViewAt;
      const fdAt = st?.fullDetailAt;
      const L = W?.loading;
      return {
        revealedAt: typeof L?.revealedAt === "number" ? L.revealedAt : null,
        allReadyAt: typeof L?.allReadyAt === "number" ? L.allReadyAt : null,
        warmMs: typeof L?.warmMs === "number" ? L.warmMs : null,
        actualTrack: W?.tour?.track?.id ?? null,
        firstViewSlots: typeof st?.firstViewSlots === "number" ? st.firstViewSlots : null,
        hasFullDetailSignal: Boolean(st && "fullDetailAt" in st),
        firstViewAt: typeof fvAt === "number" && Number.isFinite(fvAt) ? fvAt : null,
        fullDetailAt: typeof fdAt === "number" && Number.isFinite(fdAt) ? fdAt : null,
        timeOrigin: performance.timeOrigin,
        stages: W.timing,
      };
    });

    if (opts.trace || opts["opening-ledger"]) {
      const plan = opts["opening-ledger"] ? await page.evaluate(() => {
        const w = window.__windmill, id = w.tour.track.id;
        const pose = w.tour.designedPose(id, w.tour.track.start ?? 0);
        return {
          modelSha256:w.mill.sha256,
          texelNeeds: w.plans?.()[id],
          eye: pose.position.toArray(),
          quaternion: pose.quaternion.toArray(),
          areas: w.loading?.areas?.(id),
          slots: [...(w.library?.firstView ?? [])].sort(),
          files: [...(w.library?.firstFiles ?? [])].sort()
        };
      }) : undefined;
      if (plan) plan.witnesses = await page.evaluate(openingWitnesses);
      mkdirSync(outDir, { recursive: true });
      writeFileSync(join(outDir, `trace-${trackId ?? "default"}-${device.viewport.width}.json`),
        JSON.stringify({ mbps: throttleMbps, rttMs, timingMeta, plan, url: url.href, requests: ledger.map(({ startedAt, finishedAt, ...rest }) => ({
          ...rest, startMs: Math.round(startedAt - timingMeta.timeOrigin), endMs: Math.round(finishedAt - timingMeta.timeOrigin),
          ...(opts["opening-ledger"] ? {byReveal:finishedAt <= timingMeta.timeOrigin+timingMeta.revealedAt} : {}),
        })) }, null, 2));
    }
    const fvEpoch = timingMeta.firstViewAt !== null ? timingMeta.timeOrigin + timingMeta.firstViewAt : fvFallbackNow;
    const fvSec =
      timingMeta.firstViewAt !== null
        ? Number((timingMeta.firstViewAt / 1000).toFixed(2))
        : Number(((fvFallbackNow - navStart) / 1000).toFixed(2));
    const fvSlice = summarizeLedgerSlice(ledger, fvEpoch);

    let fullDetail = null;
    if (timingMeta.hasFullDetailSignal || timingMeta.fullDetailAt !== null) {
      const fdEpoch = timingMeta.fullDetailAt !== null ? timingMeta.timeOrigin + timingMeta.fullDetailAt : fdFallbackNow;
      const fdSec =
        timingMeta.fullDetailAt !== null
          ? Number((timingMeta.fullDetailAt / 1000).toFixed(2))
          : Number(((fdFallbackNow - navStart) / 1000).toFixed(2));
      const fdSlice = summarizeLedgerSlice(ledger, fdEpoch);
      fullDetail = {
        ...fdSlice,
        seconds: fdSec,
      };
    }

    const reveal = timingMeta.revealedAt !== null
      ? { ...summarizeLedgerSlice(ledger, timingMeta.timeOrigin + timingMeta.revealedAt), seconds: Number((timingMeta.revealedAt / 1000).toFixed(2)), warmSeconds: timingMeta.warmMs !== null ? Number((timingMeta.warmMs / 1000).toFixed(2)) : null }
      : null;
    const allReady = timingMeta.allReadyAt !== null
      ? { ...summarizeLedgerSlice(ledger, timingMeta.timeOrigin + timingMeta.allReadyAt), seconds: Number((timingMeta.allReadyAt / 1000).toFixed(2)) }
      : null;
    const opening = {
      trackId: trackId ?? timingMeta.actualTrack ?? "default",
      actualTrack: timingMeta.actualTrack,
      firstViewSlots: timingMeta.firstViewSlots,
      reveal,
      allReady,
      firstTexturedView: {
        ...fvSlice,
        seconds: fvSec,
        fullDetailSeconds: fullDetail?.seconds ?? null,
      },
      fullDetail,
      errors: [...errors],
    };

    if (!keepPage) {
      setLedger(null);
      await context.close();
      return { opening };
    }
    return { context, page, ledger, navStart, errors, opening };
  } catch (err) {
    setLedger(null);
    await context.close().catch(() => {});
    throw err;
  }
}

async function runBrowserProfile(browserName, baseUrl, setLedger, device, framesPerTrack, openTrackList, probeAllOpenings) {
  const launcher = browserName === "webkit" ? webkit : browserName === "chromium" ? chromium : null;
  if (!launcher) throw new Error(`Unsupported browser: ${browserName}`);

  const primaryTrack = openTrackList[0] ?? "water";
  const browser = await launcher.launch();
  try {
    const firstRun = await probeOpeningTrack(browser, baseUrl, setLedger, device, primaryTrack, true);
    const { context, page, ledger, navStart, errors, opening: primaryOpening } = firstRun;

    // Now wait for remaining background streaming (full cold load) to settle
    await page.waitForFunction(() => Boolean(window.__windmill?.stats?.frames > 25), null, { timeout: 60000 });
    await page
      .waitForFunction(
        () => {
          const W = window.__windmill;
          if (!W) return false;
          const L = W.looks;
          if (!L) return true; // older release without MaterialLibrary streaming
          if (L.library === "off" && L.lighting === "off") return true;
          const libDone =
            L.library !== "colours" &&
            L.library !== "off" &&
            L.library !== "first-view" &&
            L.library !== "first view";
          const lightDone = L.lighting !== "off";
          return libDone && lightDone;
        },
        null,
        { timeout: 180000 }
      )
      .catch(() => {});

    // Let shader compilation & uploads settle (15 frames)
    await page.evaluate(
      () =>
        new Promise((resolve) => {
          let n = 0;
          const step = () => {
            if (++n >= 15) resolve();
            else requestAnimationFrame(step);
          };
          requestAnimationFrame(step);
        })
    );
    const loadSettleMs = Date.now() - navStart;

    // Snapshot cold-load ledger before riding tracks (all initial cold assets loaded)
    const coldSnapshot = [...ledger];
    const coldByCategory = {};
    let coldBytes = 0;
    for (const item of coldSnapshot) {
      coldBytes += item.bytes;
      coldByCategory[item.category] = (coldByCategory[item.category] ?? 0) + item.bytes;
    }

    // Collect environment, framebuffer, WebGL capabilities, live texture residency, JS heap
    const envMeta = await page.evaluate(() => {
      const W = window.__windmill;
      const r = W.view.renderer;
      const gl = r.getContext();
      const canvas = r.domElement;
      const dbg = gl.getExtension("WEBGL_debug_renderer_info");
      const exts = {
        astc: Boolean(gl.getExtension("WEBGL_compressed_texture_astc")),
        etc: Boolean(gl.getExtension("WEBGL_compressed_texture_etc")),
        s3tc: Boolean(gl.getExtension("WEBGL_compressed_texture_s3tc")),
        bptc: Boolean(gl.getExtension("EXT_texture_compression_bptc")),
        timerQuery: Boolean(gl.getExtension("EXT_disjoint_timer_query_webgl2")),
      };

      // Walk scene textures to inspect live GPU residency
      const seen = new Map();
      const addTex = (tex, role) => {
        if (!tex || !tex.isTexture || seen.has(tex.uuid)) return;
        const img = tex.image;
        let width = img?.width ?? 0;
        let height = img?.height ?? 0;
        let mipCount = tex.mipmaps?.length || 1;
        let bytes = 0;
        if (tex.isCompressedTexture && Array.isArray(tex.mipmaps) && tex.mipmaps.length) {
          width = tex.mipmaps[0].width || width;
          height = tex.mipmaps[0].height || height;
          for (const m of tex.mipmaps) bytes += m.data?.byteLength ?? 0;
        } else if (width > 0 && height > 0) {
          // 1015 = HalfFloatType (8 B/px RGBA16F), 1016 = FloatType (16 B/px), else 4 B/px RGBA8
          const bpp = tex.type === 1015 ? 8 : tex.type === 1016 ? 16 : 4;
          const hasMips = tex.generateMipmaps !== false && tex.minFilter !== 1006 && tex.minFilter !== 1003;
          bytes = Math.round(width * height * bpp * (hasMips ? 4 / 3 : 1));
        }
        seen.set(tex.uuid, {
          role,
          compressed: Boolean(tex.isCompressedTexture),
          width,
          height,
          mipCount,
          bytes,
        });
      };

      addTex(W.view.scene.background, "background");
      addTex(W.view.scene.environment, "environment");
      if (W.view.sun?.shadow?.map?.texture) addTex(W.view.sun.shadow.map.texture, "shadowMap");
      W.view.scene.traverse((obj) => {
        const mats = Array.isArray(obj.material) ? obj.material : obj.material ? [obj.material] : [];
        for (const m of mats) {
          for (const k of ["map", "normalMap", "roughnessMap", "metalnessMap", "aoMap", "lightMap", "emissiveMap"]) {
            if (m[k]) addTex(m[k], k);
          }
          if (m.u) {
            for (const k of ["tBase", "tOrm", "tNormal", "tDust", "tDetailMap", "tReedSurface", "tReedPhoto", "tReliefAtlas"]) {
              if (m.u[k]?.value) addTex(m.u[k].value, `triplanar:${k}`);
            }
          }
        }
      });

      let liveTexBytes = 0;
      let liveCompressedBytes = 0;
      let liveLightmapBytes = 0;
      for (const t of seen.values()) {
        liveTexBytes += t.bytes;
        if (t.compressed) liveCompressedBytes += t.bytes;
        if (t.role === "lightMap") liveLightmapBytes += t.bytes;
      }

      const mem = performance.memory
        ? {
            source: "performance.memory",
            usedJSHeapBytes: performance.memory.usedJSHeapSize,
            totalJSHeapBytes: performance.memory.totalJSHeapSize,
            jsHeapSizeLimitBytes: performance.memory.jsHeapSizeLimit,
          }
        : {
            source: "unavailable (performance.memory not exposed in this engine)",
            usedJSHeapBytes: null,
            totalJSHeapBytes: null,
            jsHeapSizeLimitBytes: null,
          };

      const b = typeof W.batches === "function" ? W.batches() : null;
      return {
        cssWidth: canvas.clientWidth,
        cssHeight: canvas.clientHeight,
        windowDevicePixelRatio: window.devicePixelRatio,
        rendererPixelRatio: r.getPixelRatio(),
        framebufferWidth: gl.drawingBufferWidth,
        framebufferHeight: gl.drawingBufferHeight,
        webglRenderer: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
        webglVersion: gl.getParameter(gl.VERSION),
        extensions: exts,
        shadowMapEnabled: Boolean(r.shadowMap?.enabled),
        looks: W.looks ?? null,
        libraryStatus: W.library?.status ?? null,
        batches: b ? { before: b.before, after: b.after, mergedMeshes: b.meshes?.length ?? 0 } : null,
        rendererInfoMemory: { ...r.info.memory },
        liveTextureWalk: {
          count: seen.size,
          totalBytes: liveTexBytes,
          compressedBytes: liveCompressedBytes,
          lightmapBytes: liveLightmapBytes,
        },
        jsHeap: mem,
        timing: W.timing ?? null,
        tracks: W.tracks.map((t) => ({ id: t.id, label: t.label, section: t.section, kind: t.kind })),
      };
    });

    // Ride every track and collect unclamped raw rAF intervals + live renderer.info.render + optional GPU timer
    const perTrack = [];
    for (const track of envMeta.tracks) {
      const m = await page.evaluate(
        async ({ trackId, rideCount }) => {
          const W = window.__windmill;
          W.tour.idleSeconds = 600;
          W.setTrack(trackId, true);
          W.tour.s.vel = 0;

          const r = W.view.renderer;
          const gl = r.getContext();
          const timerExt = gl.getExtension("EXT_disjoint_timer_query_webgl2");

          // Warmup 10 rAFs on this track
          await new Promise((resolve) => {
            let k = 0;
            const step = () => {
              W.tour.s.set(0);
              W.tour.s.vel = 0;
              if (++k >= 10) resolve();
              else requestAnimationFrame(step);
            };
            requestAnimationFrame(step);
          });

          // Optional non-invasive GPU timer query wrapper for this track ride
          const gpuMs = [];
          const pendingQueries = [];
          const origRender = r.render.bind(r);
          if (timerExt && typeof gl.createQuery === "function") {
            r.render = function wrappedRender(scene, camera) {
              // Drain completed queries first
              while (pendingQueries.length) {
                const q = pendingQueries[0];
                const avail = gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE);
                const disjoint = gl.getParameter(timerExt.GPU_DISJOINT_EXT);
                if (!avail) break;
                pendingQueries.shift();
                if (!disjoint) {
                  const ns = gl.getQueryParameter(q, gl.QUERY_RESULT);
                  gpuMs.push(ns / 1e6);
                }
                gl.deleteQuery(q);
              }
              const q = gl.createQuery();
              gl.beginQuery(timerExt.TIME_ELAPSED_EXT, q);
              origRender(scene, camera);
              gl.endQuery(timerExt.TIME_ELAPSED_EXT);
              pendingQueries.push(q);
            };
          }

          const rawRafMs = [];
          const callsList = [];
          // Draws in the frame's other passes (the Zaan's mirror): renderer.info resets per render() call, so the main
          // pass's count (the last call, below) never included them. Informational for release 9 (the review, 2 Dec).
          const otherCallsList = [];
          let frameOther = 0;
          const renderBeforeCount = r.render;
          r.render = function countedRender(scene, camera) {
            renderBeforeCount.call(this, scene, camera);
            if (camera !== W.view.camera) frameOther += r.info.render.calls;
          };
          const trisList = [];
          const cpuList = [];

          await new Promise((resolve) => {
            let idx = 0;
            let prevT = null;
            const len = Math.max(W.tour.length, 1e-4);
            const step = (now) => {
              if (prevT !== null) {
                rawRafMs.push(now - prevT);
                callsList.push(r.info.render.calls);
                otherCallsList.push(frameOther);
                trisList.push(r.info.render.triangles);
                if (W.stats?.cpu?.length) cpuList.push(W.stats.cpu[W.stats.cpu.length - 1]);
              }
              prevT = now;
              frameOther = 0;
              const u = Math.min(1, idx / Math.max(1, rideCount - 1));
              W.tour.s.set(u * len);
              W.tour.s.vel = 0;
              idx++;
              if (rawRafMs.length >= rideCount) {
                resolve();
              } else {
                requestAnimationFrame(step);
              }
            };
            requestAnimationFrame(step);
          });

          // Restore renderer.render and drain any remaining GPU queries
          r.render = origRender;
          if (timerExt && pendingQueries.length) {
            await new Promise((res) => setTimeout(res, 60));
            for (const q of pendingQueries) {
              try {
                const avail = gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE);
                const disjoint = gl.getParameter(timerExt.GPU_DISJOINT_EXT);
                if (avail && !disjoint) {
                  gpuMs.push(gl.getQueryParameter(q, gl.QUERY_RESULT) / 1e6);
                }
                gl.deleteQuery(q);
              } catch {}
            }
          }

          return {
            rawRafMs,
            callsList,
            otherCallsList,
            trisList,
            cpuList,
            gpuMs,
            gpuTimerSupported: Boolean(timerExt),
          };
        },
        { trackId: track.id, rideCount: framesPerTrack }
      );

      const peakCalls = Math.max(...m.callsList, 0);
      const meanCalls = m.callsList.reduce((a, b) => a + b, 0) / Math.max(1, m.callsList.length);
      const peakTris = Math.max(...m.trisList, 0);
      const meanTris = m.trisList.reduce((a, b) => a + b, 0) / Math.max(1, m.trisList.length);
      const meanRaf = m.rawRafMs.reduce((a, b) => a + b, 0) / Math.max(1, m.rawRafMs.length);
      const p50Raf = percentile(m.rawRafMs, 50);
      const p95Raf = percentile(m.rawRafMs, 95);
      const p99Raf = percentile(m.rawRafMs, 99);
      const maxRaf = Math.max(...m.rawRafMs, 0);
      const over20 = m.rawRafMs.filter((x) => x > 20).length;

      perTrack.push({
        id: track.id,
        label: track.label,
        section: track.section,
        frames: m.rawRafMs.length,
        livePeakDrawCalls: peakCalls,
        // The mirror's pass (informational): peak per frame, and the frame total's peak.
        livePeakOtherPassDrawCalls: Math.max(...(m.otherCallsList ?? []), 0),
        livePeakFrameDrawCalls: Math.max(...m.callsList.map((c, i) => c + (m.otherCallsList?.[i] ?? 0)), 0),
        liveMeanDrawCalls: Number(meanCalls.toFixed(1)),
        livePeakTriangles: peakTris,
        liveMeanTriangles: Math.round(meanTris),
        rafMeanMs: Number(meanRaf.toFixed(2)),
        rafP50Ms: Number(p50Raf.toFixed(2)),
        rafP95Ms: Number(p95Raf.toFixed(2)),
        rafP99Ms: Number(p99Raf.toFixed(2)),
        rafMaxMs: Number(maxRaf.toFixed(2)),
        framesOver20ms: over20,
        cpuP95Ms: m.cpuList.length ? Number(percentile(m.cpuList, 95).toFixed(2)) : null,
        gpuTimerSupported: m.gpuTimerSupported,
        gpuSamples: m.gpuMs.length,
        gpuP50Ms: m.gpuMs.length ? Number(percentile(m.gpuMs, 50).toFixed(2)) : null,
        gpuP95Ms: m.gpuMs.length ? Number(percentile(m.gpuMs, 95).toFixed(2)) : null,
      });
    }

    // Wait briefly for any track-triggered streaming to land, then walk post-ride resident textures & total session bytes
    await page.waitForTimeout(300);
    const postRideTextureWalk = await page.evaluate(() => {
      const W = window.__windmill;
      const seen = new Map();
      const addTex = (tex, role) => {
        if (!tex || !tex.isTexture || seen.has(tex.uuid)) return;
        const img = tex.image;
        let width = img?.width ?? 0;
        let height = img?.height ?? 0;
        let mipCount = tex.mipmaps?.length || 1;
        let bytes = 0;
        if (tex.isCompressedTexture && Array.isArray(tex.mipmaps) && tex.mipmaps.length) {
          width = tex.mipmaps[0].width || width;
          height = tex.mipmaps[0].height || height;
          for (const m of tex.mipmaps) bytes += m.data?.byteLength ?? 0;
        } else if (width > 0 && height > 0) {
          const bpp = tex.type === 1015 ? 8 : tex.type === 1016 ? 16 : 4;
          const hasMips = tex.generateMipmaps !== false && tex.minFilter !== 1006 && tex.minFilter !== 1003;
          bytes = Math.round(width * height * bpp * (hasMips ? 4 / 3 : 1));
        } else if (role === "environment") {
          // PMREMGenerator CubeUV RenderTarget texture (768x1024 HalfFloat RGBA16F)
          width = 768;
          height = 1024;
          bytes = 768 * 1024 * 8;
        }
        seen.set(tex.uuid, {
          role,
          compressed: Boolean(tex.isCompressedTexture),
          width,
          height,
          mipCount,
          bytes,
        });
      };

      addTex(W.view.scene.background, "background");
      addTex(W.view.scene.environment, "environment");
      if (W.view.sun?.shadow?.map?.texture) addTex(W.view.sun.shadow.map.texture, "shadowMap");
      W.view.scene.traverse((obj) => {
        const mats = Array.isArray(obj.material) ? obj.material : obj.material ? [obj.material] : [];
        for (const m of mats) {
          for (const k of ["map", "normalMap", "roughnessMap", "metalnessMap", "aoMap", "lightMap", "emissiveMap"]) {
            if (m[k]) addTex(m[k], k);
          }
          if (m.u) {
            for (const k of ["tBase", "tOrm", "tNormal", "tDust", "tDetailMap", "tReedSurface", "tReedPhoto", "tReliefAtlas"]) {
              if (m.u[k]?.value) addTex(m.u[k].value, `triplanar:${k}`);
            }
          }
        }
      });

      let totalBytes = 0;
      let compressedBytes = 0;
      let lightmapBytes = 0;
      for (const t of seen.values()) {
        totalBytes += t.bytes;
        if (t.compressed) compressedBytes += t.bytes;
        if (t.role === "lightMap") lightmapBytes += t.bytes;
      }
      return {
        count: seen.size,
        totalBytes,
        compressedBytes,
        lightmapBytes,
        rendererInfoTextures: W.view.renderer.info.memory.textures,
      };
    });

    const sessionByCategory = {};
    let totalSessionBytes = 0;
    for (const x of ledger) {
      totalSessionBytes += x.bytes;
      sessionByCategory[x.category] = (sessionByCategory[x.category] ?? 0) + x.bytes;
    }

    setLedger(null);
    await context.close();

    // Probe any additional opening tracks (e.g. runners-open, drive-loop) in clean cold contexts
    const openingLoads = [primaryOpening];
    if (probeAllOpenings && openTrackList.length > 1) {
      const validIds = new Set(envMeta.tracks.map((t) => t.id));
      for (const tid of openTrackList.slice(1)) {
        if (validIds.size && !validIds.has(tid)) continue;
        console.log(`[perf] Probing cold opening track '${tid}' in quiet ${browserName}...`);
        const extra = await probeOpeningTrack(browser, baseUrl, setLedger, device, tid, false);
        openingLoads.push(extra.opening);
        if (extra.opening.errors.length) {
          for (const e of extra.opening.errors) errors.push(`[${tid}] ${e}`);
        }
      }
    }

    return {
      browser: browserName,
      loadSettleMs,
      firstTexturedView: primaryOpening.firstTexturedView,
      fullDetail: primaryOpening.fullDetail,
      openingLoads,
      sessionTotal: {
        bytes: totalSessionBytes,
        mb: Number((totalSessionBytes / MB).toFixed(3)),
        requests: ledger.length,
        byCategory: sessionByCategory,
      },
      coldDownload: {
        bytes: coldBytes,
        mb: Number((coldBytes / MB).toFixed(3)),
        requests: coldSnapshot.length,
        byCategory: coldByCategory,
        totalSessionBytes,
      },
      postRideTextureWalk,
      envMeta,
      perTrack,
      errors,
    };
  } finally {
    setLedger(null);
    await browser.close();
  }
}

// ── Budget evaluation & report writer ────────────────────────────────────────────────────────────

function fmtMB(bytes) {
  return `${(bytes / MB).toFixed(2)} MB`;
}

function fmtInt(n) {
  return Math.round(n).toLocaleString("en-US");
}

function evaluateGate(release, staticTracks, browserResults, budgetCfg) {
  const limits = budgetCfg.limits;
  const gateBrowserNames = budgetCfg.gateBrowsers ?? ["webkit"];
  const primaryBrowser =
    gateBrowserNames.map((n) => browserResults[n]).find(Boolean) ??
    Object.values(browserResults)[0] ??
    null;

  const staticPeakCalls = Math.max(...staticTracks.map((t) => t.peakDrawCalls), 0);
  const staticPeakTris = Math.max(...staticTracks.map((t) => t.peakTriangles), 0);
  const livePeakCalls = primaryBrowser
    ? Math.max(...primaryBrowser.perTrack.map((t) => t.livePeakDrawCalls), 0)
    : 0;
  const livePeakTris = primaryBrowser
    ? Math.max(...primaryBrowser.perTrack.map((t) => t.livePeakTriangles), 0)
    : 0;

  // Gate on live WebKit renderer.info.render.calls / .triangles when a browser ran (reflects
  // load-time batching, actual frustum culling, and live passes); fall back to the batched static
  // rail estimate in --static-only mode.
  const measuredPeakCalls = primaryBrowser ? livePeakCalls : staticPeakCalls;
  const measuredPeakTris = primaryBrowser ? livePeakTris : staticPeakTris;
  const batchInfo = primaryBrowser?.envMeta?.batches ?? null;
  const batchNote = batchInfo ? `, runtime batches ${batchInfo.before}→${batchInfo.after} meshes` : "";

  // Resident texture memory measured AFTER the full 12-track ride when a browser ran (phone tier),
  // falling back to static shipped estimate in --static-only mode.
  const postRideTexBytes = primaryBrowser?.postRideTextureWalk?.totalBytes ?? null;
  const measuredTexBytes = postRideTexBytes !== null ? postRideTexBytes : release.residentTextureMemoryBytes;
  const measuredTexMB = Number((measuredTexBytes / MB).toFixed(3));

  const sessionBytes = primaryBrowser?.sessionTotal?.bytes ?? release.totalReleaseBytes;
  const measuredSessionMB = Number((sessionBytes / MB).toFixed(3));
  const sessionLimitMB = limits.sessionTotalMB ?? limits.firstColdDownloadMB ?? 60;

  const worstTrackP95 = primaryBrowser
    ? Math.max(...primaryBrowser.perTrack.map((t) => t.rafP95Ms), 0)
    : null;
  const worstTrackId = primaryBrowser
    ? primaryBrowser.perTrack.reduce((a, b) => (b.rafP95Ms > a.rafP95Ms ? b : a), primaryBrowser.perTrack[0])?.id
    : null;

  const checks = [
    {
      metric: "Peak draw calls per frame",
      key: "peakDrawCallsPerFrame",
      measured: measuredPeakCalls,
      limit: limits.peakDrawCallsPerFrame,
      unit: "calls",
      detail: primaryBrowser
        ? `live ${primaryBrowser.browser} peak ${livePeakCalls} (static batched est. ${staticPeakCalls}${batchNote})`
        : `static batched est. ${staticPeakCalls} (no browser run)`,
      pass: measuredPeakCalls <= limits.peakDrawCallsPerFrame,
    },
    {
      metric: "Peak triangles in view",
      key: "peakTrianglesInView",
      measured: measuredPeakTris,
      limit: limits.peakTrianglesInView,
      unit: "tris",
      detail: primaryBrowser
        ? `live ${primaryBrowser.browser} peak ${fmtInt(livePeakTris)} (static batched est. ${fmtInt(staticPeakTris)})`
        : `static batched est. ${fmtInt(staticPeakTris)} (no browser run)`,
      pass: measuredPeakTris <= limits.peakTrianglesInView,
    },
    {
      metric: "Resident texture memory (post-ride, incl. mips)",
      key: "residentTextureMemoryMB",
      measured: measuredTexMB,
      limit: limits.residentTextureMemoryMB,
      unit: "MB",
      detail:
        postRideTexBytes !== null
          ? `${primaryBrowser.postRideTextureWalk.count} live textures after 12-track ride in ${primaryBrowser.browser} (static disk est. ${fmtMB(release.residentTextureMemoryBytes)})`
          : `static shipped est.: ${release.textures.materialKtx2Count} material KTX2 + ${
              release.bake.shipped.present ? `${release.bake.shipped.areas.length} shipped lightmap KTX2` : "0 shipped lightmaps"
            } + env/PMREM`,
      pass: measuredTexMB <= limits.residentTextureMemoryMB,
    },
  ];

  const openingLoads = primaryBrowser?.openingLoads?.length
    ? primaryBrowser.openingLoads
    : primaryBrowser?.firstTexturedView
    ? [
        {
          trackId: "default",
          firstTexturedView: primaryBrowser.firstTexturedView,
          fullDetail: primaryBrowser.fullDetail ?? null,
        },
      ]
    : [];
  const bwLabel = (throttleMbps > 0 ? `${throttleMbps} Mbit/s` : "uncapped") + (rttMs > 0 ? `, ${rttMs} ms RTT` : "");

  for (const op of openingLoads) {
    const fv = op.firstTexturedView;
    const fd = op.fullDetail;
    const slotsStr = op.firstViewSlots != null ? `, ${op.firstViewSlots} slots` : "";
    if (fv && limits.firstTexturedViewMB !== undefined) {
      checks.push({
        metric: `First textured view [${op.trackId}] (${primaryBrowser.browser}, ${bwLabel})`,
        key: `firstTexturedViewMB:${op.trackId}`,
        measured: fv.mb,
        limit: limits.firstTexturedViewMB,
        unit: "MB",
        detail: `${fv.seconds.toFixed(2)} s over ${fv.requests} HTTP responses (colour+ORM${slotsStr})`,
        pass: fv.mb <= limits.firstTexturedViewMB,
      });
    }
    if (fv && limits.firstTexturedViewSec !== undefined) {
      checks.push({
        metric: `First textured view time [${op.trackId}] (${primaryBrowser.browser}, ${bwLabel})`,
        key: `firstTexturedViewSec:${op.trackId}`,
        measured: fv.seconds,
        limit: limits.firstTexturedViewSec,
        unit: "s",
        detail: `${fv.mb.toFixed(2)} MB transferred before opening track colour+ORM ready`,
        pass: fv.seconds <= limits.firstTexturedViewSec,
      });
    }
    if (fd && limits.fullDetailMB !== undefined) {
      checks.push({
        metric: `Full detail [${op.trackId}] (${primaryBrowser.browser}, ${bwLabel})`,
        key: `fullDetailMB:${op.trackId}`,
        measured: fd.mb,
        limit: limits.fullDetailMB,
        unit: "MB",
        detail: `${fd.seconds.toFixed(2)} s over ${fd.requests} HTTP responses (colour+ORM+normals${slotsStr})`,
        pass: fd.mb <= limits.fullDetailMB,
      });
    }
  }

  // The reveal and phase 2's end, per opening track (release 8; they replace the first view and full detail, which now
  // happen behind the loading screen).
  for (const op of openingLoads) {
    const rv = op.reveal, ar = op.allReady;
    if (limits.revealMB !== undefined) checks.push({
      metric: `Reveal [${op.trackId}] (${primaryBrowser.browser}, ${bwLabel})`, key: `revealMB:${op.trackId}`,
      measured: rv ? rv.mb : Infinity, limit: limits.revealMB, unit: "MB",
      detail: rv ? `${rv.seconds.toFixed(2)} s over ${rv.requests} HTTP responses before the loading screen lifted (warm pass ${rv.warmSeconds ?? "?"} s)` : "the loading screen never lifted (or no W.loading)",
      pass: !!rv && rv.mb <= limits.revealMB,
    });
    if (limits.revealSec !== undefined) checks.push({
      metric: `Reveal time [${op.trackId}] (${primaryBrowser.browser}, ${bwLabel})`, key: `revealSec:${op.trackId}`,
      measured: rv ? rv.seconds : Infinity, limit: limits.revealSec, unit: "s",
      detail: rv ? `${rv.mb.toFixed(2)} MB transferred before the first view was finished` : "the loading screen never lifted (or no W.loading)",
      pass: !!rv && rv.seconds <= limits.revealSec,
    });
    if (limits.allReadySec !== undefined) checks.push({
      metric: `Every map in [${op.trackId}] (${primaryBrowser.browser}, ${bwLabel})`, key: `allReadySec:${op.trackId}`,
      measured: ar ? ar.seconds : Infinity, limit: limits.allReadySec, unit: "s",
      detail: ar ? `${ar.mb.toFixed(2)} MB by then (phase 2's end: any track switches at once)` : "phase 2 never finished (or no W.loading)",
      pass: !!ar && ar.seconds <= limits.allReadySec,
    });
  }

  checks.push({
    metric: `Session total download (all 12 tracks${primaryBrowser ? `, ${primaryBrowser.browser}` : ""})`,
    key: "sessionTotalMB",
    measured: measuredSessionMB,
    limit: sessionLimitMB,
    unit: "MB",
    detail: primaryBrowser
      ? `${primaryBrowser.sessionTotal.requests} HTTP responses across full 12-track phone ride`
      : `static release total (no browser run)`,
    pass: measuredSessionMB <= sessionLimitMB,
  });

  if (worstTrackP95 !== null) {
    checks.push({
      metric: `Per-track p95 rAF (${primaryBrowser.browser} 390x844 @3x)`,
      key: "trackP95RafMs",
      measured: worstTrackP95,
      limit: limits.trackP95RafMs,
      unit: "ms",
      detail: `worst track: ${worstTrackId} (${worstTrackP95.toFixed(2)} ms)`,
      pass: worstTrackP95 <= limits.trackP95RafMs,
    });
  }

  // Known exceedances (the review, 2 Dec: like the placement ratchet): a budget a track exceeds passes only when the
  // budget's "known" list names that metric and track with its measured ceiling, cause, fix, owner and release; anything
  // over the listed ceiling, or a track not listed, is a breach. The budget itself never changes.
  const known = Array.isArray(budget.known) ? budget.known : [];
  const drawCheck = checks.find((c) => c.key === "peakDrawCallsPerFrame");
  if (drawCheck && primaryBrowser && drawCheck.measured > drawCheck.limit) {
    const over = primaryBrowser.perTrack.filter((t) => t.livePeakDrawCalls > drawCheck.limit);
    const listed = over.map((t) => ({ t, k: known.find((k) => k.metric === "peakDrawCallsPerFrame" && k.track === t.id) }));
    const ok = listed.every(({ t, k }) => k && t.livePeakDrawCalls <= k.max);
    drawCheck.pass = ok;
    drawCheck.known = listed.map(({ t, k }) => ({ track: t.id, measured: t.livePeakDrawCalls, listedMax: k?.max ?? null, within: !!k && t.livePeakDrawCalls <= k.max, cause: k?.cause, fix: k?.fix, owner: k?.owner, release: k?.release }));
    drawCheck.detail += ` | ${listed.map(({ t, k }) => k ? `${t.id} ${t.livePeakDrawCalls}: KNOWN EXCEEDANCE (listed ≤ ${k.max}${t.livePeakDrawCalls > k.max ? ", OVER IT" : ""}; ${k.cause}; fix: ${k.fix}, ${k.owner}, ${k.release})` : `${t.id} ${t.livePeakDrawCalls}: not listed`).join("; ")}`;
  }
  for (const k of known) {
    const t = primaryBrowser?.perTrack.find((x) => x.id === k.track);
    if (k.metric === "peakDrawCallsPerFrame" && t && t.livePeakDrawCalls <= (drawCheck?.limit ?? Infinity)) {
      if (drawCheck) drawCheck.detail += ` | listed exceedance ${k.track} is inside the budget now (${t.livePeakDrawCalls}): remove it from the list`;
    }
  }
  if (budgetCfg.phoneOpening) {
    for (const check of checks) {
      if (/^(revealMB|revealSec|allReadySec):/.test(check.key)) check.infoOnly = true;
    }
  }
  const passed = checks.every((c) => c.pass || c.infoOnly);
  return {
    passed,
    primaryBrowser: primaryBrowser?.browser ?? null,
    checks,
  };
}

function buildMarkdownReport(payload) {
  const { when, label: lbl, distArg: distIn, release, staticTracks, browserResults, gate } = payload;
  const wk = browserResults.webkit ?? null;
  const ch = browserResults.chromium ?? null;
  const primary = wk ?? ch;

  // Merge per-track static + live rows and sort WORST TRACK FIRST (by primary p95 rAF desc, then peak tris desc)
  const merged = staticTracks.map((st) => {
    const w = wk?.perTrack.find((x) => x.id === st.id) ?? null;
    const c = ch?.perTrack.find((x) => x.id === st.id) ?? null;
    const sortKeyRaf = (w ?? c)?.rafP95Ms ?? 0;
    const sortKeyTris = Math.max(st.peakTriangles, (w ?? c)?.livePeakTriangles ?? 0);
    return { st, w, c, sortKeyRaf, sortKeyTris };
  });
  merged.sort((a, b) => b.sortKeyRaf - a.sortKeyRaf || b.sortKeyTris - a.sortKeyTris);

  const lines = [];
  lines.push(`# WP-29 Phone Budget Report — \`${lbl}\``);
  lines.push("");
  lines.push(`- **${payload.scope === "static inventory only" ? "Static inventory verdict (live gate unverified)" : "Verdict"}:** **${gate.passed ? "PASS" : "FAIL (BREACH)"}**`);
  lines.push(`- **Release tested:** \`${distIn}\` (resolved: \`${relative(REPO_ROOT, release.distDir) || "."}\`)`);
  lines.push(`- **Timestamp:** ${when}`);
  lines.push(
    `- **Model:** \`models/${release.model.name}\` (${fmtMB(release.model.fileBytes)}, sha256 \`${release.model.sha256.slice(0, 12)}\`, tracks SHA match: ${release.model.tracksShaMatch ? "YES" : "NO"}, ${release.model.totalPrimitives} primitives → ${release.model.batchedDrawGroups ?? release.model.totalPrimitives} batched groups, ${fmtInt(release.model.totalTriangles)} tris)`
  );
  lines.push("");

  // Gate summary table
  lines.push("## Budget Gate Summary (Decimal MB, Inclusive Ceilings)");
  lines.push("");
  lines.push("| Metric | Measured | Ceiling | Status | Notes |");
  lines.push("| --- | ---: | ---: | :---: | --- |");
  for (const c of gate.checks) {
    const measStr =
      c.unit === "tris" || c.unit === "calls" ? fmtInt(c.measured) : `${c.measured.toFixed(2)} ${c.unit}`;
    const limStr =
      c.unit === "tris" || c.unit === "calls" ? fmtInt(c.limit) : `${c.limit} ${c.unit}`;
    lines.push(`| ${c.metric} | ${measStr} | ${limStr} | **${c.infoOnly ? "INFO" : c.pass ? (c.known?.length ? "KNOWN EXCEEDANCE" : "PASS") : "BREACH"}** | ${c.detail} |`);
  }
  lines.push("");

  // Opening-track cold loads table (release 8: the reveal and phase 2's end at configured bandwidth)
  if (primary?.openingLoads?.length) {
    const bwTitle = (throttleMbps > 0 ? `${throttleMbps} Mbit/s` : "uncapped") + (rttMs > 0 ? `, ${rttMs} ms RTT` : "");
    const L = budget.limits;
    lines.push(`## Opening-Track Cold Loads (${primary.browser} 390×844 @3x, ${bwTitle})`);
    lines.push("");
    lines.push(`| Opening Track | Reveal (≤ ${L.revealMB} MB / ≤ ${L.revealSec} s) | Warm pass | Every map in (≤ ${L.allReadySec} s) | Reveal breakdown |`);
    lines.push("| --- | ---: | ---: | ---: | --- |");
    for (const op of primary.openingLoads) {
      const rv = op.reveal, ar = op.allReady;
      const fmtCats = (byCat) =>
        Object.entries(byCat ?? {})
          .sort((a, b) => b[1] - a[1])
          .map(([k, v]) => `${k} ${fmtMB(v)}`)
          .join(", ");
      const rvPass = !!rv && rv.mb <= (L.revealMB ?? Infinity) && rv.seconds <= (L.revealSec ?? Infinity);
      const arPass = !!ar && ar.seconds <= (L.allReadySec ?? Infinity);
      lines.push(
        `| \`${op.trackId}\` | ${rv ? `**${fmtMB(rv.bytes)}** / ${rv.seconds.toFixed(2)} s (${rvPass ? "PASS" : "BREACH"})` : "never"} | ${rv?.warmSeconds ?? "—"} s | ${ar ? `${ar.seconds.toFixed(2)} s, ${fmtMB(ar.bytes)} (${arPass ? "PASS" : "BREACH"})` : "never"} | ${rv ? fmtCats(rv.byCategory) : "—"} |`
      );
    }
    lines.push("");
  }
  if (payload.desktopInfo) {
    const d = payload.desktopInfo;
    lines.push(`Desktop (informational, not gated): ${d.browser} ${d.viewport} at ${d.mbps} Mbit/s, \`${d.trackId}\`: reveal ${d.reveal ? `${d.reveal.seconds.toFixed(2)} s, ${fmtMB(d.reveal.bytes)}` : "never"} (aim ≤ ${d.aimSec} s)${d.allReady ? `; every map in ${d.allReady.seconds.toFixed(2)} s` : ""}.`);
    lines.push("");
  }

  // Download & byte accounting
  lines.push("## Bytes & Texture Residency Inventory");
  lines.push("");
  lines.push("| Category | Disk Bytes | Est. Phone GPU VRAM (ASTC 4×4 + mips) | Status |");
  lines.push("| --- | ---: | ---: | --- |");
  lines.push(`| Total release directory (${release.totalFiles} files) | ${fmtMB(release.totalReleaseBytes)} (${fmtInt(release.totalReleaseBytes)} B) | — | Release on disk |`);
  lines.push(
    `| Material KTX2 textures (${release.textures.materialKtx2Count} files) | ${fmtMB(release.textures.materialKtx2FileBytes)} (${fmtInt(release.textures.materialKtx2FileBytes)} B) | ${fmtMB(release.textures.materialKtx2VramAstcBytes)} (RGBA8 worst-case: ${fmtMB(release.textures.materialKtx2VramRgba8Bytes)}) | ${release.textures.materialKtx2Count ? "Shipped" : "None in release"} |`
  );
  if (release.bake.shipped.present) {
    lines.push(
      `| Baked lightmaps (${release.bake.shipped.areas.length} areas, phone 1K KTX2) | ${fmtMB(release.bake.shipped.phoneLightmapKtx2Bytes)} (${fmtInt(release.bake.shipped.phoneLightmapKtx2Bytes)} B) | ${fmtMB(release.bake.shipped.phoneVramAstcBytes)} | **Shipped** |`
    );
  } else if (release.bake.staged?.present) {
    lines.push(
      `| Baked lightmaps (${release.bake.staged.areas.length} areas in \`app/public/bake/\`, phone 1K KTX2) | ${fmtMB(release.bake.staged.phoneLightmapKtx2Bytes)} (+ probes/manifests = ${fmtMB(release.bake.staged.phoneDiskBytes)}) | ${fmtMB(release.bake.staged.phoneVramAstcBytes)} | Staged only (not counted in shipped total) |`
    );
  }
  lines.push(
    `| Shipped KTX2 total (materials + shipped lightmaps) | ${fmtMB(release.textures.shippedKtx2FileBytes)} (${fmtInt(release.textures.shippedKtx2FileBytes)} B) | ${fmtMB(release.textures.materialKtx2VramAstcBytes + (release.bake.shipped.present ? release.bake.shipped.phoneVramAstcBytes : 0))} | Shipped |`
  );
  lines.push(
    `| Environment HDRI + PMREM${release.env.shadowMapEnabled ? " + 1K shadow map" : ""} | ${fmtMB(release.env.hdriFileBytes)} | ${fmtMB(release.env.hdriVramBytes + release.env.pmremVramBytes + release.env.shadowMapVramBytes)} | ${release.env.present ? `Preset \`${release.env.preset}\`` : "Fallback RoomEnvironment PMREM"} |`
  );
  lines.push(
    `| **Total resident texture memory (shipped)** | — | **${fmtMB(release.residentTextureMemoryBytes)}** | Ceiling ${budget.limits.residentTextureMemoryMB} MB |`
  );
  if (primary) {
    if (primary.firstTexturedView) {
      const fv = primary.firstTexturedView;
      const fvCats = Object.entries(fv.byCategory)
        .sort((a, b) => b[1] - a[1])
        .map(([k, v]) => `${k} ${fmtMB(v)}`)
        .join(", ");
      lines.push(
        `| **First textured view (${primary.browser} 390×844 @3x)** | **${fmtMB(fv.bytes)}** (${fv.requests} reqs, **${fv.seconds.toFixed(2)} s**) | — | ${fvCats} |`
      );
    }
    const sess = primary.sessionTotal ?? primary.coldDownload;
    const cats = Object.entries(sess.byCategory)
      .sort((a, b) => b[1] - a[1])
      .map(([k, v]) => `${k} ${fmtMB(v)}`)
      .join(", ");
    lines.push(
      `| **Session total after all 12 tracks (${primary.browser} 390×844 @3x)** | **${fmtMB(sess.bytes)}** (${sess.requests} reqs) | **${fmtMB(primary.postRideTextureWalk?.totalBytes ?? release.residentTextureMemoryBytes)}** (${primary.postRideTextureWalk?.count ?? "?"} live tex) | ${cats} |`
    );
  }
  lines.push("");

  // Staged/Shipped bake area breakdown
  const bakeBlock = release.bake.shipped.present ? release.bake.shipped : release.bake.staged;
  if (bakeBlock?.present) {
    lines.push(`### WP-22 Baked Areas (${bakeBlock.shipped ? "Shipped in Release" : "Staged in `app/public/bake/` — Not Yet Shipped in This Release"})`);
    lines.push("");
    lines.push("| Area | Anchor | 1K Lightmap | 1K Disk | Probes + Manifest | Est. ASTC 4×4 VRAM | 2K Desktop Disk |");
    lines.push("| --- | --- | --- | ---: | ---: | ---: | ---: |");
    for (const a of bakeBlock.areas) {
      lines.push(
        `| \`${a.area}\` | \`${a.anchor}\` | ${a.phone1kDims} | ${(a.phone1kFileBytes / 1000).toFixed(1)} KB | ${((a.probesBytes + a.manifestBytes) / 1000).toFixed(1)} KB | ${fmtMB(a.phone1kVramAstcBytes)} | ${fmtMB(a.desktop2kFileBytes)} |`
      );
    }
    lines.push("");
  }

  // Browser environment metadata
  if (Object.keys(browserResults).length) {
    lines.push("## Browser Runtime & Framebuffer Diagnostics (390×844 CSS px, Requested DPR 3)");
    lines.push("");
    lines.push("| Browser | Actual Framebuffer | Window DPR / Renderer DPR | WebGL Renderer | Batches | Cold Settle | Live Walk Textures | JS Heap | GPU Timer Query | Errors |");
    lines.push("| --- | --- | :---: | --- | :---: | ---: | --- | --- | --- | ---: |");
    for (const br of Object.values(browserResults)) {
      const em = br.envMeta;
      const heapStr =
        em.jsHeap.usedJSHeapBytes !== null
          ? `${fmtMB(em.jsHeap.usedJSHeapBytes)} (${em.jsHeap.source})`
          : em.jsHeap.source;
      const gpuStr = em.extensions.timerQuery ? "Supported" : "Unsupported";
      const batchStr = em.batches ? `${em.batches.before}→${em.batches.after}` : "n/a";
      lines.push(
        `| \`${br.browser}\` | ${em.framebufferWidth}×${em.framebufferHeight} (CSS ${em.cssWidth}×${em.cssHeight}) | ${em.windowDevicePixelRatio} / ${em.rendererPixelRatio} | ${em.webglRenderer} | ${batchStr} | ${(br.loadSettleMs / 1000).toFixed(1)} s | ${em.liveTextureWalk.count} (${fmtMB(em.liveTextureWalk.totalBytes)}) | ${heapStr} | ${gpuStr} | ${br.errors.length} |`
      );
    }
    lines.push("");
  }

  // Per-track table (worst track first)
  lines.push("## Per-Track Metrics (Worst Track First)");
  lines.push("");
  lines.push(
    "| Track | Section | Static Batched Calls / Tris | WebKit Live Peak Calls / Tris | WebKit rAF p50 / p95 / max (ms) | >20ms Frames | Chromium rAF p95 (ms) | GPU p95 (ms) |"
  );
  lines.push("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |");
  for (const row of merged) {
    const { st, w, c } = row;
    const wkLive = w ? `${w.livePeakDrawCalls} / ${fmtInt(w.livePeakTriangles)}${w.livePeakOtherPassDrawCalls ? ` (+${w.livePeakOtherPassDrawCalls} mirror; frame ${w.livePeakFrameDrawCalls})` : ""}` : "—";
    const wkRaf = w ? `${w.rafP50Ms.toFixed(1)} / **${w.rafP95Ms.toFixed(1)}** / ${w.rafMaxMs.toFixed(1)}` : "—";
    const wkOver = w ? `${w.framesOver20ms}/${w.frames}` : "—";
    // Chromium's rAF p95 is headless Chrome for Testing's own pacing, not the app's (2 Dec, a quiet GPU: an EMPTY page paced
    // at p50 33-67 ms, p95 117, max 150, with Chromium's backgrounding/occlusion throttling off too); the app's own CPU per
    // frame in it is the number that speaks for the app. Informational either way: the gate's p95 is WebKit's.
    const chRaf = c ? `${c.rafP95Ms.toFixed(1)} (headless pacing; app CPU p95 ${c.cpuP95Ms ?? "?"})` : "—";
    const gpuStr =
      w?.gpuP95Ms !== null && w?.gpuP95Ms !== undefined
        ? `${w.gpuP95Ms.toFixed(2)}`
        : c?.gpuP95Ms !== null && c?.gpuP95Ms !== undefined
        ? `${c.gpuP95Ms.toFixed(2)} (chr)`
        : "n/a";
    lines.push(
      `| \`${st.id}\` | ${st.section} | ${st.peakDrawCalls} / ${fmtInt(st.peakTriangles)} | ${wkLive} | ${wkRaf} | ${wkOver} | ${chRaf} | ${gpuStr} |`
    );
  }
  lines.push("");
  return lines.join("\n");
}

// Time the public route (the simulation and its worker start normally), with a fresh cold context
// per deep link. Stop each secondary opening when the actual reveal is measured. Only the full ride
// needs to wait for background streaming. Sound stays disabled in all browser checks.
async function phoneOpenings(dist, tracks, profile, trace = false) {
  const server = await startStaticServer(dist, profile.mbps, profile.rttMs, profile.encoding);
  const browser = await webkit.launch();
  const rows = [];
  try {
    for (const track of tracks) {
      server.warmOpening(track.id);
      const { viewport, isMobile, hasTouch, deviceScaleFactor } = budget.device;
      const context = await browser.newContext({ viewport, isMobile, hasTouch, deviceScaleFactor });
      try {
        const page = await context.newPage();
        server.setLedger([]);
        if (opts["opening-uploads"]) {
          const { observeUploads } = await import("./opening-analysis/upload.mjs");
          await page.addInitScript(observeUploads, opts["opening-uploads"] === "fenced");
        }
        await page.addInitScript(() => {
          const present = () => {
            const overlay = document.querySelector("#loading");
            if (!overlay || !overlay.classList.contains("done") || Number(getComputedStyle(overlay).opacity) > 0) {
              requestAnimationFrame(present);
              return;
            }
            requestAnimationFrame(() => { window.__phonePresented = performance.now(); });
          };
          requestAnimationFrame(present);
        });
        await page.goto(`${server.baseUrl}?track=${encodeURIComponent(track.id)}&sound=off`, { waitUntil: "commit" });
        const ready = await page.waitForFunction(() => typeof window.__phonePresented === "number", null,
          { timeout: 150000 }).then(() => true, () => false);
        const result = await page.evaluate(() => {
          const w = window.__windmill;
          const at = window.__phonePresented;
          const opening = window.__millOpening;
          if(opening?.active) {
            const scene=opening.scene, i=scene.inventory;
            return {ms:at??null,epoch:performance.timeOrigin+(at??performance.now()),track:scene.track,ready:scene.frames>0 && i.materials>0 && i.textures>0 && i.lightmap && i.probes>0 && (scene.track!=="water" || (i.water>0 && i.sails>0)),inventory:i,failures:[]};
          }
          return { ms: at ?? null, epoch: performance.timeOrigin + (at ?? performance.now()),
            track: w?.tour?.track.id ?? null, ready: w?.loading?.atReveal?.ready === true,
            failures: [...(w?.library?.status.failed ?? []), ...(w?.baked?.()?.status.failed ?? [])] };
        });
        const {paths,...wire} = server.wireAt(result.epoch,true);
        const jsTransfers=paths.filter(p=>/\.m?js$/.test(p.path));
        const jsBytes=jsTransfers.reduce((n,p)=>n+p.bytes,0);
        const bootstrapBytes=jsBytes+paths.filter(p=>p.path==="/" || /\.(html|css)$/.test(p.path)).reduce((n,p)=>n+p.bytes,0);
        if (opts["opening-breakdown"]) {
          const timing = await page.evaluate(() => ({
            origin: performance.timeOrigin,
            sceneReady: window.__millOpening?.firstAt,
            marks: Object.fromEntries(performance.getEntriesByType("mark").filter(e => e.name.startsWith("opening:"))
              .map(e => [e.name.slice(8), e.startTime])),
            resources: performance.getEntriesByType("resource").filter(e => e.startTime <= window.__phonePresented)
              .map(e => ({ path:new URL(e.name).pathname, cause:e.initiatorType, start:e.startTime,
                first:e.responseStart, end:e.responseEnd })),
            uploads: window.__openingUploadEvents
          }));
          mkdirSync(outDir, {recursive:true});
          writeFileSync(join(outDir, track.id + "-breakdown.json"), JSON.stringify({
            id:track.id, profile, presented:result.ms, ...timing,
            atPacket:timing.marks.packet === undefined ? null : server.wireAt(timing.origin+timing.marks.packet,true),
            requests:server.requestLedger(timing.origin,result.epoch)
          })+"\n");
        }
        if (trace && ready && opts["request-ledger"]) await page.screenshot({path:join(outDir,track.id+"-first.png"),scale:"css"});
        let looked = false;
        if (ready && result.ready) {
          const yaw = await page.evaluate(() => (window.__millOpening?.active ? window.__millOpening.scene : window.__windmill).tour.yaw.value);
          await page.mouse.move(viewport.width / 2, viewport.height / 2);
          await page.mouse.down();
          await page.mouse.move(viewport.width / 2 + 60, viewport.height / 2, { steps: 4 });
          looked = await page.waitForFunction((before) => Math.abs((window.__millOpening?.active ? window.__millOpening.scene : window.__windmill).tour.yaw.value - before) > 0.01,
            yaw, { timeout: 500 }).then(() => true, () => false);
          await page.mouse.up();
        }
        if (trace && ready && opts["request-ledger"]) {
          mkdirSync(outDir,{recursive:true});
          await page.waitForFunction(()=>window.__windmill?.loading?.allReady(),null,{timeout:180000});
          const settled=await page.evaluate(()=>({origin:performance.timeOrigin,allReadyMs:window.__windmill.loading.allReadyAt}));
          await page.screenshot({path:join(outDir,track.id+"-settled.png"),scale:"css"});
          const requests=server.requestLedger(settled.origin,result.epoch);
          writeFileSync(join(outDir,track.id+"-requests.json"),JSON.stringify({track:track.id,profile,revealMs:result.ms,
            allReadyMs:settled.allReadyMs,requests},null,2)+"\n");
        }
        const pass = ready && looked && result.ms < profile.revealSec * 1000 && result.track === track.id && result.ready && !result.failures.length;
        rows.push({ id: track.id, ...result, ...wire, jsBytes,jsTransfers,bootstrapBytes,...(trace?{paths}:{}), looked, pass });
        console.log(`[perf] public ${track.id}: ${result.ms === null ? "still loading at deadline" : (result.ms / 1000).toFixed(3) + " s"}, ${fmtMB(wire.bytes)}; ${pass ? "PASS" : "BREACH"}`);
      } finally {
        await context.close();
      }
    }
  } finally {
    await browser.close();
    await server.close();
  }
  return rows;
}

// ── Main ─────────────────────────────────────────────────────────────────────────────────────────

async function main() {
  const when = new Date().toISOString();
  if (opts["packet-timing"]) {
    if (opts.profile !== "phone-slow" || !browsers.includes("webkit")) throw new Error("Packet timing requires phone-slow and WebKit");
    const { measurePacket } = await import("./packet-timing.mjs");
    const result = await measurePacket(webkit, await startStaticServer(distReal, throttleMbps, rttMs), budget.device);
    const meetsTime = result.ms < budget.phoneOpening.revealSec * 1000 && result.looked && !result.errors.length;
    mkdirSync(outDir, {recursive:true});
    writeFileSync(join(outDir,"packet-timing.json"),JSON.stringify({when, scope:"standalone experiment",mbps:throttleMbps,rttMs,...result,meetsTime},null,2)+"\n");
    console.log(result.track, result.ms, "ms", result.bytes, "bytes", result.requests, "requests", meetsTime ? "inside time limit" : "over time limit or failed");
    process.exitCode = meetsTime ? 0 : 1;
    return;
  }
  console.log(`[perf] Inspecting release: ${distArg} (${distReal})`);
  const release = inspectRelease(distReal);
  if (opts["opening-ledger"]) {
    const server = await startStaticServer(distReal, throttleMbps, rttMs, profile?.encoding);
    const browser = await webkit.launch();
    try {
      for (const id of openingTracks) {
        if (!release.tracks.some(t => t.id === id)) throw new Error("Unknown opening " + id);
        const { opening } = await probeOpeningTrack(browser, server.baseUrl, server.setLedger, budget.device, id);
        if (opening.actualTrack !== id || !opening.reveal || opening.errors.length) throw new Error("Incomplete opening ledger: " + id);
        console.log(id, opening.firstViewSlots, "slots", opening.reveal.bytes, "wire bytes", opening.reveal.seconds, "s");
      }
    } finally { await browser.close(); await server.close(); }
    return;
  }
  if(opts["opening-stream"]){
    const phone=PROFILES["phone-cdn"], server=await startStaticServer(distReal,phone.mbps,phone.rttMs,phone.encoding), browser=await webkit.launch();
    try{
      const {streamingProof}=await import("../../app/tools/opening-proof/stream.mjs");
      const routes=opts["opening-tracks"]?release.tracks.filter(t=>openingTracks.includes(t.id)):release.tracks;
      if(!routes.length)throw new Error("No public stream routes selected");
      const ok=await streamingProof(browser,server,budget.device,routes,outDir);
      if(!ok)process.exitCode=1;
    }finally{await browser.close();await server.close();}
    return;
  }
  if (opts["public-openings-only"]) {
    if (!budget.phoneOpening || !browsers.includes("webkit")) throw new Error("Public openings require the phoneOpening budget and WebKit");
    const selected = (opts.trace || opts["opening-breakdown"]) && opts["opening-tracks"] ? openingTracks.map(id => {
      const track = release.tracks.find(t => t.id === id);
      if (!track) throw new Error("Unknown track " + id);
      return track;
    }) : release.tracks;
    const rows = await phoneOpenings(distReal, selected, profile ?? budget.phoneOpening, !!opts.trace);
    const passed = rows.length === selected.length && rows.length > 0 && rows.every(row => row.pass);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, "public-openings.json"), JSON.stringify({ when, scope: "public openings", model: release.model.sha256,
      profile: profile ?? budget.phoneOpening, rows, passed }, null, 2) + "\n");
    process.exitCode = passed ? 0 : 1;
    return;
  }
  const staticTracks = sampleStaticVisibility(release.tracks, release.sceneInfo, budget.device, staticSamples);

  console.log(
    `[perf] Model: ${release.model.name} (${fmtMB(release.model.fileBytes)}, ${release.model.totalPrimitives} prims, ${fmtInt(release.model.totalTriangles)} tris, ${release.model.trackCount} tracks, SHA match=${release.model.tracksShaMatch})`
  );
  console.log(
    `[perf] Release total: ${fmtMB(release.totalReleaseBytes)} | Shipped KTX2: ${fmtMB(release.textures.shippedKtx2FileBytes)} | Est. texture VRAM: ${fmtMB(release.residentTextureMemoryBytes)}`
  );
  if (release.bake.staged?.present) {
    console.log(
      `[perf] Staged bake (not shipped in release): ${release.bake.staged.areas.length} areas, phone 1K KTX2=${fmtMB(release.bake.staged.phoneLightmapKtx2Bytes)}, ASTC VRAM=${fmtMB(release.bake.staged.phoneVramAstcBytes)}`
    );
  }

  const browserResults = {};
  if (browsers.length) {
    const server = await startStaticServer(distReal, throttleMbps, rttMs, profile?.encoding);
    const gateBrowserSet = new Set(budget.gateBrowsers ?? ["webkit"]);
    try {
      for (const b of browsers) {
        const bwDesc = (throttleMbps > 0 ? `${throttleMbps} Mbit/s` : "uncapped") + (rttMs > 0 ? `, ${rttMs} ms RTT` : "");
        const probeAll = gateBrowserSet.has(b);
        console.log(
          `[perf] Riding ${release.tracks.length} tracks in quiet ${b} (390x844 @3x, ${rideFrames} frames/track, ${bwDesc}, openings=${(probeAll ? openingTracks : [openingTracks[0]]).join(",")})...`
        );
        const res = await runBrowserProfile(
          b,
          server.baseUrl,
          server.setLedger,
          budget.device,
          rideFrames,
          openingTracks,
          probeAll
        );
        browserResults[b] = res;
        const worst = res.perTrack.reduce((x, y) => (y.rafP95Ms > x.rafP95Ms ? y : x), res.perTrack[0]);
        for (const op of res.openingLoads ?? []) {
          const fdInfo = op.fullDetail
            ? `, fullDetail=${fmtMB(op.fullDetail.bytes)} (${op.fullDetail.seconds.toFixed(2)}s)`
            : "";
          console.log(
            `[perf] ${b} [${op.trackId}]: reveal=${op.reveal ? `${fmtMB(op.reveal.bytes)} (${op.reveal.seconds.toFixed(2)}s, warm ${op.reveal.warmSeconds}s)` : "never"}, allReady=${op.allReady ? `${op.allReady.seconds.toFixed(2)}s` : "never"}; library firstView=${fmtMB(op.firstTexturedView.bytes)} (${op.firstTexturedView.seconds.toFixed(2)}s)${fdInfo}`
          );
        }
        console.log(
          `[perf] ${b}: session=${fmtMB(res.sessionTotal.bytes)} (${res.sessionTotal.requests} reqs), fb=${res.envMeta.framebufferWidth}x${res.envMeta.framebufferHeight} (DPR ${res.envMeta.windowDevicePixelRatio}->${res.envMeta.rendererPixelRatio}), worst p95=${worst.rafP95Ms.toFixed(2)}ms (${worst.id}), draws main peak ${Math.max(...res.perTrack.map((t) => t.livePeakDrawCalls), 0)} + mirror peak ${Math.max(...res.perTrack.map((t) => t.livePeakOtherPassDrawCalls ?? 0), 0)} (frame peak ${Math.max(...res.perTrack.map((t) => t.livePeakFrameDrawCalls ?? 0), 0)}), wire ${fmtMB(res.sessionTotal.bytes)} of ${fmtMB(res.sessionTotal.rawBytes ?? res.sessionTotal.bytes)} raw, errors=${res.errors.length}`
        );
      }
    } finally {
      await server.close();
    }
  }

  // Desktop, informational (release 8, the review: a desktop  at modest bandwidth): the reveal of the
  // first opening track in Chromium at budget.desktopInfo's size and bandwidth. Not a gate.
  let desktopInfo = null;
  if (budget.desktopInfo && browsers.includes("chromium")) {
    const di = budget.desktopInfo;
    const server = await startStaticServer(distReal, di.bandwidthMbps ?? 30);
    const browser = await chromium.launch();
    try {
      const device = { viewport: di.viewport ?? { width: 1280, height: 800 }, deviceScaleFactor: 1, hasTouch: false, isMobile: false };
      const { opening } = await probeOpeningTrack(browser, server.baseUrl, server.setLedger, device, openingTracks[0]);
      desktopInfo = { browser: "chromium", viewport: `${device.viewport.width}x${device.viewport.height}`, mbps: di.bandwidthMbps ?? 30, aimSec: di.revealSec, trackId: opening.trackId, reveal: opening.reveal, allReady: opening.allReady };
      console.log(`[perf] desktop (informational) chromium ${desktopInfo.viewport} at ${desktopInfo.mbps} Mbit/s [${opening.trackId}]: reveal=${opening.reveal ? `${fmtMB(opening.reveal.bytes)} (${opening.reveal.seconds.toFixed(2)}s)` : "never"} (aim <= ${di.revealSec}s), allReady=${opening.allReady ? `${opening.allReady.seconds.toFixed(2)}s` : "never"}`);
    } finally {
      await browser.close();
      await server.close();
    }
  }

  const gate = evaluateGate(release, staticTracks, browserResults, budget);
  const phone = profile ?? budget.phoneOpening;
  const publicOpenings = phone && browsers.includes("webkit") ? await phoneOpenings(distReal, release.tracks, phone) : [];
  for (const row of publicOpenings) {
    gate.checks.push({ metric: `Finished public opening [${row.id}] < ${phone.revealSec} s`, key: `publicReveal:${row.id}`,
      measured: row.ms === null ? Infinity : row.ms / 1000, limit: phone.revealSec, unit: "s", pass: row.pass,
      detail: `${phone.mbps} Mbit/s, ${phone.rttMs} ms RTT, ${fmtMB(row.bytes)} in ${row.requests} responses, including partial bodies; ${row.ms === null ? "still loading at deadline" : "overlay transparent"}` });
  }
  if (phone && !opts["static-only"] && !publicOpenings.length) {
    gate.checks.push({ metric: "Cold WebKit deep links measured", key: "publicOpeningCoverage",
      measured: 0, limit: release.tracks.length, unit: "tracks", pass: false,
      detail: "The phone release verdict requires the WebKit public opening run" });
  }
  gate.passed = gate.checks.every((check) => check.pass || check.infoOnly);
  const payload = {
    scope: opts["static-only"] ? "static inventory only" : "release",
    publicOpenings, desktopInfo,
    schema: "windmill-perf-report-v1",
    when,
    label,
    distArg,
    budgetPath: relative(REPO_ROOT, budgetPath),
    budget,
    release: { ...release, tracks: undefined, sceneInfo: undefined },
    staticTracks,
    browserResults,
    gate,
  };

  mkdirSync(outDir, { recursive: true });
  const jsonPath = join(outDir, `${label}.json`);
  writeFileSync(jsonPath, JSON.stringify(payload, null, 2) + "\n");
  const md = buildMarkdownReport(payload);
  const labelMdPath = join(outDir, `${label}.md`);
  writeFileSync(labelMdPath, md);
  if (!skipReport) {
    const mdPath = join(outDir, "report.md");
    writeFileSync(mdPath, md);
    console.log(`[perf] Wrote ${relative(REPO_ROOT, mdPath)}, ${relative(REPO_ROOT, labelMdPath)}, and ${relative(REPO_ROOT, jsonPath)}`);
  } else {
    console.log(`[perf] Wrote ${relative(REPO_ROOT, labelMdPath)} and ${relative(REPO_ROOT, jsonPath)} (--skip-report)`);
  }

  console.log(`\n=== WP-29 ${opts["static-only"] ? "STATIC INVENTORY" : "PHONE BUDGET GATE"} (${label}): ${gate.passed ? "PASS" : "FAIL (BREACH)"} ===`);
  for (const c of gate.checks) {
    const tag = c.infoOnly ? "INFO  " : c.pass ? (c.known?.length ? "KNOWN " : "PASS  ") : "BREACH";
    console.log(`  [${tag}] ${c.metric}: ${c.measured} ${c.unit} <= ${c.limit} ${c.unit} (${c.detail})`);
  }
  if (!gate.passed) {
    process.exit(1);
  }
}

main().catch((err) => {
  console.error("[perf] Fatal error:", err);
  process.exit(2);
});
