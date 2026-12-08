// The placement gate reads the held pose from review/placement/<id>/objects.json.
// Overlay the current bake solves so a re-solve takes effect before the next outline run.
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { basename, join, relative } from 'node:path';
import { imageSize } from '../../app/tools/placement/check.ts';

export const floors = ['ground-floor', 'drive-floor', 'stage', 'exterior'];
export const readJSON = (path) => JSON.parse(readFileSync(path, 'utf8'));
export const contents = (path) => (existsSync(path) ? readdirSync(path).sort() : []);
export const clipID = (clip) =>
  basename(clip)
    .replace(/\.(mov|mp4|jpe?g|heic|png)$/i, '')
    .toUpperCase();

function legacyFloor(id, area) {
  if (/^(gf-|2036-f|2053$|rr-t)/.test(id) || /^runners-|^ground-floor/.test(area)) return 'ground-floor';
  if (/^(df-|2037$|2052-t29$)/.test(id) || area === 'drive-floor') return 'drive-floor';
  if (/^(st-|2042-f93$|2051-f195$|2052-t25$)/.test(id)) return 'stage';
  if (/^(ext-|2058$|2065$)/.test(id)) return 'exterior';
  return null;
}

export function loadCameras(root) {
  const byID = new Map(),
    outlines = new Map();
  const sheets = join(root, 'review/placement');
  for (const id of contents(sheets)) {
    const path = join(sheets, id, 'objects.json');
    if (!existsSync(path)) continue;
    const meta = readJSON(path);
    outlines.set(id, meta);
    const floor = legacyFloor(id, '');
    if (!floor || !meta.frame || !existsSync(meta.frame)) continue;
    const [width, height] = imageSize(meta.frame); // w/h in objects.json are the small rendered outline
    const clip = id.match(/\d{4}/)?.[0];
    const still = /IMG_\d+\.jpe?g$/i.test(meta.frame);
    byID.set(id, {
      ...meta.camera,
      id,
      width,
      height,
      floor,
      clip: clip ? 'IMG_' + clip : null,
      frame: still ? 0 : id.match(/-f(\d+)$/) ? Number(id.match(/-f(\d+)$/)[1]) : null,
      pts_s: still ? 0 : null,
      time_s: still ? 0 : null,
      frame_file: relative(root, meta.frame),
      solve_file: relative(root, path)
    });
  }
  const refIndex = join(root, 'local/material-refs/refs_index.json');
  const refs = new Map((existsSync(refIndex) ? readJSON(refIndex).video_frames : []).map((r) => [r.file, r]));
  const bake = join(root, 'local/bake');
  for (const name of contents(bake).filter((n) => /^cameras_[^.]+\.json$/.test(n))) {
    const path = join(bake, name),
      doc = readJSON(path);
    const rows = Array.isArray(doc.frames) ? doc.frames.map((r) => [r.key, r]) : Object.entries(doc);
    for (const [key, row] of rows) {
      if (!row?.pos || /candidate|reject/i.test(row.status ?? '') || row.source === 'commons') continue;
      // Unadopted alternate static/free stage fits are beside the actual two Red Room cameras.
      if (name === 'cameras_2042_rr_solve.json' && !key.startsWith('rr_')) continue;
      let id = row.id ?? key;
      if (name === 'cameras_2036_director.json') id = '2036-f' + row.frame;
      id = String(id).replace(/^rr_/, 'rr-');
      const floor = row.floor ?? legacyFloor(id, row.area ?? '');
      if (!floors.includes(floor)) continue;
      const ref = refs.get(basename(row.file_rel ?? ''));
      const noteClip = row.note?.match(/\bIMG_\d+/i)?.[0];
      const clip =
        row.clip ?? doc.clip ?? noteClip ?? ref?.source ?? (id.startsWith('rr-') ? 'IMG_2053' : null);
      const explicitTime = row.note?.match(/\bt\s*=\s*(\d+(?:\.\d+)?)s\b/i);
      const rrTime = id.match(/^rr-t([\d.]+)$/);
      const still = /\.jpe?g$/i.test(row.note?.match(/IMG_\d+\.jpe?g/i)?.[0] ?? clip ?? '');
      // Old rolls include approximate times, and the rr-t11.5 filename disagrees with its extraction
      // index. Keep these cameras for their own labels; don't match an inventory pixel by a guessed time.
      const exactTime =
        row.time_s ??
        row.seconds ??
        (explicitTime
          ? Number(explicitTime[1])
          : rrTime
            ? !ref || ref.timestamp_s === Number(rrTime[1])
              ? Number(rrTime[1])
              : null
            : (ref?.timestamp_s ?? (still ? 0 : null)));
      const old = byID.get(id);
      const c = {
        id,
        pos: row.pos,
        ypr: row.ypr,
        f_mm: row.f_mm ?? doc.f_mm,
        capYawDeg: row.cap_yaw_deg ?? old?.capYawDeg ?? 0,
        sailDeg: row.sail_roll_deg ?? old?.sailDeg ?? 0,
        width: row.width ?? doc.width ?? old?.width,
        height: row.height ?? doc.height ?? old?.height,
        frame:
          row.frame_ordinal ??
          (name === 'cameras_2036_director.json' || row.clip ? row.frame : null) ??
          (still ? 0 : old?.frame),
        pts: row.pts ?? null,
        pts_s:
          row.pts_s ??
          (row.pts != null
            ? row.time_s
            : still
              ? 0
              : name === 'cameras_2036_director.json'
                ? row.seconds
                : null),
        role: row.role,
        solved_on: row.solved_on,
        floor,
        clip: clip ? clipID(clip) : (old?.clip ?? null),
        time_s: exactTime,
        frame_file: row.file_rel ?? old?.frame_file,
        solve_file: relative(root, path)
      };
      if (
        ![c.pos, c.ypr].every((v) => v?.length === 3 && v.every(Number.isFinite)) ||
        ![c.width, c.height, c.f_mm].every((v) => Number.isFinite(v) && v > 0)
      )
        throw Error(path + ': invalid camera ' + id);
      if (old && old.solve_file.startsWith('local/bake/')) throw Error('Duplicate active solve ID ' + id);
      byID.set(id, c);
    }
  }
  // The tracker verifies anchor exposure identity against the decoded clip. Preserve both the
  // extractor's timestamp and the actual variable-rate presentation timestamp for that exposure.
  for (const id of contents(join(root, 'local/track'))) {
    const path = join(root, 'local/track', id, 'anchors.json');
    if (!existsSync(path)) continue;
    for (const a of readJSON(path)) {
      const c = byID.get(a.id);
      if (!c || c.frame_file !== a.file_rel || c.clip !== 'IMG_' + id) continue;
      c.frame = a.frame;
      c.pts_s = a.time_s;
      if (c.time_s === null && /^rr-t[0-9.]+$/.test(c.id)) c.time_s = Number(c.id.slice(4));
    }
  }
  return { byID, outlines };
}

// Never borrow a nearby solve of the same moving camera.
export function frameCameras(cameras, clip, time, frame) {
  if (Number.isInteger(frame)) return cameras.filter((c) => c.clip === clipID(clip) && c.frame === frame);
  return cameras.filter(
    (c) =>
      c.clip === clipID(clip) &&
      [c.time_s, c.pts_s].some((t) => Number.isFinite(t) && Math.abs(t - time) < 1e-6)
  );
}
