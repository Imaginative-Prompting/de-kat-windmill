import { existsSync, readFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { PLYLoader } from '../../app/node_modules/three/examples/jsm/loaders/PLYLoader.js';
import { clipID, readJSON } from './cameras.mjs';

function records(doc, name) {
  const entries = doc[name] ?? doc.frames ?? doc;
  return Array.isArray(entries) ? entries : Object.values(entries);
}

export function loadTrack(root, id) {
  let dir = join(root, 'local/track', id);
  if (!existsSync(join(dir, 'cameras.json')) && existsSync(join(root, '../..', 'local/track', id, 'cameras.json')))
    dir = join(root, '../..', 'local/track', id);
  const path = join(dir, 'cameras.json');
  if (!existsSync(path)) return null;
  const doc = readJSON(path),
    keyfile = join(dir, 'keyframes.json');
  const keys = existsSync(keyfile) ? records(readJSON(keyfile), 'keyframes') : null;
  const manifest = existsSync(join(dir, 'frames.json')) ? readJSON(join(dir, 'frames.json')) : {};
  const frames = new Map((manifest.frames ?? []).map((f) => [f.frame, f]));
  const cameras = [];
  for (const r of records(doc, 'cameras')) {
    if (!r?.pos || !r.ypr || r.aligned === false || r.registered === false || r.reliable === false) continue;
    const f = frames.get(r.frame),
      width = r.width ?? doc.width ?? manifest.width,
      height = r.height ?? doc.height ?? manifest.height;
    const floor = r.floor ?? (id === '2053' ? 'ground-floor' : null);
    const clip = clipID(r.clip ?? doc.clip ?? 'IMG_' + id);
    const time_s = r.time_s ?? f?.time_s;
    if (![time_s, r.f_mm, width, height].every(Number.isFinite))
      throw Error(path + ': incomplete track camera ' + r.frame);
    cameras.push({
      ...r,
      id: 'track-' + id + '-f' + r.frame,
      track_clip: id,
      clip,
      pts: r.pts ?? f?.pts ?? null,
      pts_s: r.pts_s ?? f?.time_s ?? time_s,
      time_s,
      width,
      height,
      floor,
      native_width: manifest.source_width ?? width,
      native_height: manifest.source_height ?? height,
      solve_file: relative(root, path),
      frame_file:
        r.file_rel ??
        relative(root, join(dir, 'frames', f?.name ?? 'f' + String(r.frame).padStart(6, '0') + '.jpg'))
    });
  }
  return { id, dir, keys, cameras };
}

export function cloudDensity(root, tracks, floor, z) {
  const bins = new Map(),
    sources = [];
  for (const t of tracks) {
    if (!t.cameras.some((c) => c.floor === floor)) continue;
    const path = join(t.dir, 'points.ply');
    if (!existsSync(path)) continue;
    const buf = readFileSync(path),
      g = new PLYLoader().parse(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
    const p = g.getAttribute('position');
    let kept = 0;
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i),
        y = p.getY(i),
        h = p.getZ(i) - z;
      if (!Number.isFinite(x + y + h) || h < 0.2 || h > 2) continue;
      const ix = Math.floor(x * 10),
        iy = Math.floor(y * 10),
        k = ix + ',' + iy;
      bins.set(k, (bins.get(k) ?? 0) + 1);
      kept++;
    }
    sources.push({ path: relative(root, path), vertices: p.count, in_height_band: kept });
  }
  return { summary: { sources, height_above_floor_m: [0.2, 2], cell_m: 0.1 }, bins };
}
