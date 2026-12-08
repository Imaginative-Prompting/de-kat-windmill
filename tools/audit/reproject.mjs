#!/usr/bin/env node
// node tools/audit/reproject.mjs [2053|2052] [--anchors] [--legacy-px-gate]
// Default scores every selected keyframe with p90 <= 10 cm (px rule reported, gated only beyond d* = f_px * 0.10 / 12)
// and per-object pass on median p90 <= 10 cm. --legacy-px-gate restores the original strict cm-and-px frame gate.
// --anchors is a separate preliminary report.
import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  closeSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { loadModel, setState } from '../../app/tools/clash/analyze.ts';
import { isGlass, nodeName } from '../../app/src/model/mill.ts';
import { pixelRay, toBlender } from '../../app/tools/placement/check.ts';
import { Vector3 } from '../../app/node_modules/three/build/three.module.js';
import { loadCameras, readJSON } from './cameras.mjs';
import { inventories, project, resolveExposures } from './plan.mjs';
import { loadTrack } from './track-input.mjs';

export function selectedCameras(root, clip, anchors) {
  if (anchors) {
    const cams = [...loadCameras(root).byID.values()].filter((c) => c.clip === 'IMG_' + clip && c.frame_file);
    resolveExposures(root, [], cams);
    return cams;
  }
  const track = loadTrack(root, clip);
  if (!track?.keys?.length) throw Error('No selected keyframes in local/track/' + clip + '/keyframes.json');
  const byFrame = new Map(track.cameras.map((c) => [c.frame, c])),
    seen = new Set();
  return track.keys.map((k) => {
    const frame = typeof k === 'number' ? k : k.frame,
      c = byFrame.get(frame);
    if (!Number.isInteger(frame) || seen.has(frame))
      throw Error('Invalid or repeated selected frame ' + frame);
    seen.add(frame);
    if (!c)
      return {
        id: 'track-' + clip + '-f' + frame,
        frame,
        time_s: k.time_s ?? null,
        pts: k.pts ?? null,
        frame_file: k.file_rel ?? null,
        unscorable_reason: 'selected exposure has no world pose'
      };
    if (k.time_s != null && Math.abs(k.time_s - c.time_s) > 1e-6)
      throw Error('Keyframe time disagrees with pose: ' + frame);
    return { ...c, frame_file: k.file_rel ?? c.frame_file };
  });
}

// The gate's basis, in Blender east/north/up; a track can supply its OpenCV matrix directly.
export function cameraBasis(c) {
  const W = c.width,
    H = c.height;
  const dir = (x, y) => pixelRay(c, x, y, W, H).dir;
  const forward = dir(W / 2, H / 2);
  const orthogonal = (d) => d.addScaledVector(forward, -d.dot(forward)).normalize();
  return [orthogonal(dir(W, H / 2)), orthogonal(dir(W / 2, H)), forward].map(toBlender);
}

function architecture(mesh, inventoryNodes) {
  const material = mesh.material,
    lib = material?.userData?.library ?? {};
  for (let o = mesh; o; o = o.parent) {
    const name = nodeName(o);
    if (inventoryNodes.has(name)) return name;
    if (name.startsWith('obj:'))
      return /(?:^|[-:])(wall|door|window|cabinet|display-case)(?:-|$)/.test(name) ? name : null;
    if (name.startsWith('part:')) {
      if (/^part:(red-room|drying-shed)$/.test(name)) return name;
      if (/wall|cladding|stage-skirt|shed-door/.test([lib.material, lib.variant, material?.name].join(' ')))
        return name;
      return /(?:^|[-:])(wall|door|window|cabinet)(?:-|$)/.test(name) ? name : null;
    }
  }
  return null;
}

function sceneMeshes(model, inventoryNodes) {
  const meshes = [];
  model.root.traverseVisible((mesh) => {
    if (!mesh.isMesh || isGlass(mesh.material)) return;
    for (let o = mesh; o; o = o.parent) if (/^cloth:(?!bare$)/.test(nodeName(o))) return;
    meshes.push({ mesh, target: architecture(mesh, inventoryNodes) });
  });
  return meshes;
}

// Indexed mesh triangles expanded into a compact float32 stream. All opaque meshes take part in
// visibility, including those which have no architectural edge target.
function exportPose(path, meshes, objectIDs) {
  const groups = [],
    v = new Vector3(),
    fd = openSync(path, 'w');
  try {
    for (const { mesh, target } of meshes) {
      const g = mesh.geometry,
        p = g.attributes.position,
        ix = g.index,
        n = ix?.count ?? p.count;
      const vertices = new Float32Array(n * 3);
      for (let j = 0; j < n; j++) {
        v.fromBufferAttribute(p, ix ? ix.getX(j) : j).applyMatrix4(mesh.matrixWorld);
        vertices[j * 3] = v.x;
        vertices[j * 3 + 1] = -v.z;
        vertices[j * 3 + 2] = v.y;
      }
      writeFileSync(fd, vertices);
      groups.push([n / 3, objectIDs.get(target) ?? 0]);
    }
  } finally {
    closeSync(fd);
  }
  return { path, groups };
}

function ensurePersonMasks(root, clip, frames, tempDir) {
  if (process.platform !== 'darwin') return { backend: 'unavailable-non-macos', paths: new Map() };
  const swiftSrc = join(import.meta.dirname, 'person_mask.swift');
  if (!existsSync(swiftSrc)) return { backend: 'unavailable-missing-helper', paths: new Map() };
  const binDir = join(root, 'local/cache');
  const bin = join(binDir, 'windmill-person-mask');
  mkdirSync(binDir, { recursive: true });
  const needBuild = !existsSync(bin) || statSync(swiftSrc).mtimeMs > statSync(bin).mtimeMs;
  if (needBuild) {
    const comp = spawnSync('swiftc', ['-O', swiftSrc, '-o', bin], { stdio: 'pipe' });
    if (comp.status !== 0) {
      return { backend: 'unavailable-swiftc-failed', paths: new Map() };
    }
  }
  const maskDir = join(root, 'local/track', clip, 'person-masks-v1');
  mkdirSync(maskDir, { recursive: true });
  const pairs = [];
  const paths = new Map();
  for (const f of frames) {
    if (!f.path || f.unscorable_reason) continue;
    const dstName = (f.id || 'frame-' + f.frame).replace(/[^A-Za-z0-9_.-]/g, '_') + '.png';
    pairs.push({ src: f.path, dst: dstName });
    paths.set(f.id, join(maskDir, dstName));
  }
  if (!pairs.length) return { backend: 'apple-vision-2stage-cpu', paths };
  const pmManifest = join(tempDir, 'person-masks.json');
  writeFileSync(pmManifest, JSON.stringify(pairs));
  const run = spawnSync(bin, [pmManifest, maskDir], { stdio: 'inherit' });
  if (run.status !== 0) {
    return { backend: 'unavailable-vision-error', paths: new Map() };
  }
  return { backend: 'apple-vision-2stage-cpu', paths };
}

export async function runReprojection(
  root,
  clip,
  { anchors = false, legacyPxGate = false, personMask = true, minSharpness = 7.5 } = {}
) {
  if (!/^\d+$/.test(clip)) throw Error('Expected numeric clip id, e.g. 2053');
  const cameras = selectedCameras(root, clip, anchors);
  if (!cameras.length) throw Error('No eligible cameras for IMG_' + clip);
  const inventoriesByFloor = [...new Set(cameras.map((c) => c.floor).filter(Boolean))].map((f) =>
    inventories(root, f)
  );
  const named = new Set(),
    missing = [];
  for (const { items } of inventoriesByFloor)
    for (const i of items) {
      if (!['wall', 'window', 'door', 'cabinet', 'display-case'].includes(i.kind)) continue;
      const candidates = [...new Set([i.model?.node, ...(i.model?.candidate_nodes ?? [])].filter(Boolean))];
      if (i.model?.status === 'missing')
        missing.push({ id: i.id, kind: i.kind, source: i.source, candidates });
      for (const node of candidates) for (const n of [node, 'obj:' + node, 'part:' + node]) named.add(n);
    }
  const glb = join(root, 'app/public/models/mill-grey.glb'),
    sha = createHash('sha256').update(readFileSync(glb)).digest('hex');
  const model = await loadModel(glb, join(root, 'spec/drive.json')),
    meshes = sceneMeshes(model, named);
  const targets = [...new Set(meshes.map((m) => m.target).filter(Boolean))].sort();
  if (!targets.length) throw Error('Model contains no architectural edge targets');
  const ids = new Map(targets.map((n, i) => [n, i + 1])),
    dir = mkdtempSync(join(tmpdir(), 'windmill-reproject-'));
  try {
    const poses = [],
      seen = new Map(),
      frames = [];
    for (const c of cameras) {
      const path = c.frame_file && resolve(root, c.frame_file);
      if (c.unscorable_reason || !path || !existsSync(path)) {
        frames.push({ ...c, unscorable_reason: c.unscorable_reason ?? 'selected source image missing' });
        continue;
      }
      const state = { sailDeg: c.sailDeg ?? 0, capYawDeg: c.capYawDeg ?? 0 },
        key = JSON.stringify(state);
      if (!seen.has(key)) {
        setState(model, { ...state, label: c.id });
        const i = poses.length;
        poses.push(exportPose(join(dir, 'pose-' + i + '.bin'), meshes, ids));
        seen.set(key, i);
      }
      frames.push({ ...c, path, pose: seen.get(key), basis: cameraBasis(c) });
    }
    const out = join(root, 'review/audit', 'reproject-' + clip + (anchors ? '-anchors' : ''));
    mkdirSync(out, { recursive: true });
    let track_coverage = null;
    if (!anchors) {
      const trackDir = join(root, 'local/track', clip);
      const doc = readJSON(join(trackDir, 'cameras.json'));
      const rows = Array.isArray(doc) ? doc : (doc.frames ?? Object.values(doc.cameras));
      const statsPath = join(trackDir, 'report.json');
      const stats = existsSync(statsPath) ? readJSON(statsPath) : {};
      track_coverage = {
        offered: rows.length,
        world_poses: rows.filter((c) => c.pos && c.ypr).length,
        selected: cameras.length,
        models: (stats.model_reports ?? []).map((m) => ({
          id: m.id,
          registered: m.registered,
          alignment_rms_cm: m.alignment?.inlier_rms_cm ?? m.alignment?.rms_residual_cm ?? null,
          alignment_inliers: m.alignment?.inliers ?? null,
          alignment_all_median_cm: m.alignment?.all_median_cm ?? null,
          alignment_median_cm: m.alignment?.inlier_median_cm ?? m.alignment?.median_residual_cm ?? null
        }))
      };
    }
    const pm = personMask
      ? ensurePersonMasks(root, clip, frames, dir)
      : { backend: 'disabled', paths: new Map() };
    for (const f of frames) {
      const mpath = pm.paths.get(f.id);
      if (mpath && existsSync(mpath)) f.person_mask_path = mpath;
    }
    const manifest = join(dir, 'input.json');
    writeFileSync(
      manifest,
      JSON.stringify({
        clip,
        mode: anchors ? 'anchor baseline' : 'all selected keyframes',
        poses,
        targets,
        missing: missing.filter(
          (i) =>
            !i.candidates.some(
              (n) => targets.includes(n) || targets.includes('obj:' + n) || targets.includes('part:' + n)
            )
        ),
        frames,
        track_coverage,
        model_sha256: sha,
        legacy_px_gate: Boolean(legacyPxGate),
        person_mask_backend: pm.backend,
        min_sharpness: minSharpness,
        out
      })
    );
    const code = await new Promise((ok, reject) => {
      const child = spawn('python3', [join(import.meta.dirname, 'score_edges.py'), manifest], {
        stdio: 'inherit',
        env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1', OPENBLAS_NUM_THREADS: '1', OMP_NUM_THREADS: '1' }
      });
      child.on('error', reject);
      child.on('close', ok);
    });
    if (code !== 0) throw Error('CPU edge scorer failed with exit ' + code);
    return { out, report: readJSON(join(out, 'report.json')) };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const args = process.argv.slice(2);
  const allowedFlags = new Set(['--anchors', '--legacy-px-gate', '--no-person-mask']);
  if (
    args.some((a) => a.startsWith('-') && !allowedFlags.has(a)) ||
    args.filter((a) => !a.startsWith('-')).length > 1
  ) {
    console.error('usage: node tools/audit/reproject.mjs [clip-number] [--anchors] [--legacy-px-gate] [--no-person-mask]');
    process.exitCode = 2;
  } else {
    const r = await runReprojection(project, args.find((a) => !a.startsWith('-')) ?? '2053', {
      anchors: args.includes('--anchors'),
      legacyPxGate: args.includes('--legacy-px-gate'),
      personMask: !args.includes('--no-person-mask')
    });
    console.log(r.out + '/report.json — ' + r.report.verdict + ' (' + r.report.frames.length + ' frames)');
    if (r.report.verdict !== 'pass') process.exitCode = 1;
  }
}
