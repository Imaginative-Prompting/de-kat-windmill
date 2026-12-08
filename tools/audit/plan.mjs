#!/usr/bin/env node
// node tools/audit/plan.mjs <ground-floor|drive-floor|stage|exterior>
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { loadModel, setState } from '../../app/tools/clash/analyze.ts';
import {
  castBlender,
  circularControl,
  controlOffset,
  FLAG_CONTROLS_M,
  isLabelFile
} from '../../app/tools/placement/check.ts';
import { clipID, contents, floors, frameCameras, loadCameras, readJSON } from './cameras.mjs';
import {
  comparison,
  fixedSection,
  floorContact,
  floorHeight,
  indexNodes,
  nearestModelPoints,
  outline,
  resolveNode,
  round
} from './geometry.mjs';
import { renderPlan } from './render-plan.mjs';
import { loadTrack, cloudDensity } from './track-input.mjs';

export const project = resolve(import.meta.dirname, '../..');
const key = (id) => id?.replace(/^(obj|part|missing):/, '');
const positiveSize = (s) => Array.isArray(s) && s.length === 2 && s.every((n) => Number.isFinite(n) && n > 0);

function labelKind(id) {
  const kinds = [
    ['display-case', /display-case/],
    ['cabinet', /cabinet/],
    ['window', /window/],
    ['sign', /notice|plaque|sign-/],
    ['door', /door/],
    ['wall', /wall$|red-room$/],
    ['stair', /stair|ladder/],
    ['fence', /fence|railing|barrier|gate/],
    ['lamp', /lamp|lantern/],
    ['board', /board/]
  ];
  return kinds.find(([, re]) => re.test(id))?.[0] ?? 'prop';
}

export function inventories(root, floor, draftsOnly = false) {
  let files = [join('spec/inventory', floor + '.json')];
  if (draftsOnly || !existsSync(join(root, files[0])))
    files = ['a', 'b']
      .map((p) => join('spec/inventory', p, floor + '.json'))
      .filter((p) => existsSync(join(root, p)));
  const items = [],
    boundary = [];
  for (const file of files) {
    const doc = readJSON(join(root, file)),
      ids = new Set();
    if (!Array.isArray(doc.items)) throw Error(file + ': expected items array');
    for (const row of doc.items) {
      if (!row.id || ids.has(row.id)) throw Error(file + ': missing or duplicate inventory id ' + row.id);
      ids.add(row.id);
      const plan_points = (row.plan_points ?? []).map((g) => ({
        ...g,
        pixels: g.pixels ?? g.points?.map((p) => p.px),
        image_size: g.image_size ?? g.frame_size
      }));
      items.push({ ...row, plan_points, source: file, observations: [] });
    }
    for (const b of doc.boundary ?? []) boundary.push({ ...b, wall: b.wall ?? b.wall_id, source: file });
  }
  return { files, items, boundary };
}

// Older passes annotated saved grids by nominal seek time. Verify those pixels against the
// tracker's full-rate thumbnails; the two nearest VFR exposures can straddle that time.
export function resolveExposures(root, items, cameras) {
  const evidence = [];
  const stills = new Set(
    contents(join(root, 'data/capture-2026-11-30'))
      .filter((p) => /\.(jpe?g|heic|png)$/i.test(p))
      .map(clipID)
  );
  for (const i of items)
    for (const g of i.plan_points) if (stills.has(clipID(g.clip))) Object.assign(g, { frame: 0, pts_s: 0 });
  const clips = new Set(
    [...cameras.map((c) => c.clip), ...items.flatMap((i) => i.plan_points.map((g) => clipID(g.clip)))].filter(
      Boolean
    )
  );
  for (const clip of clips) {
    const id = clip.replace(/^IMG_/, ''),
      refs = new Map();
    const add = (file, row) => {
      if (file) {
        if (!refs.has(file)) refs.set(file, []);
        refs.get(file).push(row);
      }
    };
    for (const c of cameras)
      if (c.clip === clip && !c.track_clip && !Number.isInteger(c.frame)) add(c.frame_file, c);
    for (const i of items)
      for (const g of i.plan_points) {
        if (clipID(g.clip) !== clip || Number.isInteger(g.frame)) continue;
        const pass = g.source_pass ?? i.source.match(/inventory\/([ab])\//)?.[1];
        const folder = i.source
          .split('/')
          .at(-1)
          .replace(/-floor\.json$|\.json$/, '');
        const path = join('local', 'audit-' + pass, 'grid', folder);
        const grid = contents(join(root, path)).find((f) => {
          const m = f.match(/^(.+)_t([\d.]+)_grid\./);
          return m && clipID(m[1]) === clip && Number(m[2]) === g.time_s;
        });
        const file = g.file_rel ?? g.frame_reference ?? (grid ? join(path, grid) : null);
        add(file, g);
        if (file) g.frame_reference = file;
      }
    if (!refs.size) continue;
    const out = spawnSync('python3', [join(import.meta.dirname, 'exposures.py'), root, id], {
      input: JSON.stringify({
        files: [...refs.keys()],
        known: cameras.filter((c) => c.clip === clip && Number.isInteger(c.frame) && c.frame_file)
      }),
      encoding: 'utf8',
      env: { ...process.env, OPENBLAS_NUM_THREADS: '1' }
    });
    if (out.status !== 0) throw Error('Exposure match failed: ' + (out.stderr || out.error));
    for (const r of JSON.parse(out.stdout)) {
      for (const row of refs.get(r.file)) Object.assign(row, { frame: r.frame, pts: r.pts, pts_s: r.pts_s });
      evidence.push({ clip, ...r });
    }
  }
  return evidence;
}

export function validateCamera(model, c, label) {
  const offsets = [];
  for (const p of label?.controls ?? []) {
    if (!p.model_xyz || circularControl(p.model_xyz, castBlender(model, c, p.his, c.width, c.height, p.on)))
      continue;
    const d = controlOffset(c, p.his, c.width, c.height, p.model_xyz);
    if (d !== null) offsets.push(d);
  }
  offsets.sort((a, b) => a - b);
  const median = offsets.length ? offsets[Math.floor((offsets.length - 1) / 2)] : null;
  return {
    controls: offsets.length,
    median_cm: median === null ? null : round(median * 100, 2),
    status: median === null ? 'unchecked' : median > FLAG_CONTROLS_M ? 'needs re-solve' : 'checked'
  };
}

export function contactObservation(c, group, source, cast) {
  const size = group.image_size ?? [c.native_width ?? c.width, c.native_height ?? c.height];
  if (
    !positiveSize(size) ||
    !Array.isArray(group.pixels) ||
    Math.abs(size[0] / size[1] / (c.width / c.height) - 1) > 0.002
  )
    throw Error(source + ': invalid image size, aspect or pixels');
  const xyz = group.pixels.map((px) => {
    if (
      !Array.isArray(px) ||
      px.length !== 2 ||
      !px.every(Number.isFinite) ||
      px.some((v, i) => v < 0 || v >= size[i])
    )
      throw Error(source + ': pixel outside declared frame ' + JSON.stringify(px));
    return cast([(px[0] * c.width) / size[0], (px[1] * c.height) / size[1]]);
  });
  return {
    camera: c.id,
    source,
    clip: c.clip,
    time_s: group.time_s ?? c.time_s,
    frame: group.frame ?? c.frame ?? null,
    pts_s: group.pts_s ?? c.pts_s ?? (c.track_clip ? c.time_s : null),
    on: group.on ?? 'floor datum',
    pixels: group.pixels,
    image_size: size,
    world_xyz_m: xyz.map((p) => p?.map((v) => round(v, 5)) ?? null),
    camera_status: c.quality.status,
    dropped: xyz.filter((p) => !p).length
  };
}

export function loadPlacementLabels(labelsDir) {
  return new Map(
    contents(labelsDir)
      .filter((f) => isLabelFile(f))
      .map((f) => {
        const row = readJSON(join(labelsDir, f));
        return [row.camera, row];
      })
  );
}

export async function buildPlan(root, floor, { draftsOnly = false } = {}) {
  if (!floors.includes(floor)) throw Error('Choose floor ' + floors.join(' | '));
  const file = 'app/public/models/mill-grey.glb',
    glb = join(root, file);
  const sha = createHash('sha256').update(readFileSync(glb)).digest('hex');
  const model = await loadModel(glb, join(root, 'spec/drive.json')),
    z = floorHeight(model, floor),
    nodes = indexNodes(model);
  const { byID, outlines } = loadCameras(root),
    { files, items, boundary } = inventories(root, floor, draftsOnly);
  const trackRoot = existsSync(join(root, 'local/track'))
    ? join(root, 'local/track')
    : join(root, '../..', 'local/track');
  const tracks = contents(trackRoot)
    .map((id) => loadTrack(root, id))
    .filter(Boolean);
  const cameras = [...byID.values(), ...tracks.flatMap((t) => t.cameras)].filter((c) => c.floor === floor);
  const labelsDir = join(root, 'spec/placement');
  const labels = loadPlacementLabels(labelsDir);
  const exposure_matches = resolveExposures(root, items, cameras);
  const needs = new Map(),
    posed = (c) => setState(model, { sailDeg: c.sailDeg ?? 0, capYawDeg: c.capYawDeg ?? 0, label: c.id });
  const addNeed = (clip, time, reason, id, g) => {
    const k = JSON.stringify([clip, time, reason, g?.frame]);
    if (!needs.has(k))
      needs.set(k, {
        clip,
        time_s: time,
        frame: g?.frame ?? null,
        pts_s: g?.pts_s ?? null,
        reason,
        items: []
      });
    if (!needs.get(k).items.includes(id)) needs.get(k).items.push(id);
  };
  const lines = fixedSection(model, z + 1);
  const labelledFrames = new Map(
    cameras.filter((c) => labels.has(c.id)).map((c) => [c.frame_file, labels.get(c.id)])
  );
  for (const c of cameras) {
    const label = labels.get(c.id) ?? labelledFrames.get(c.frame_file);
    if (label?.controls?.length) posed(c);
    c.quality = validateCamera(model, c, label);
  }
  for (const item of items) {
    for (const g of item.plan_points ?? []) {
      if (typeof g.clip !== 'string' || !Number.isFinite(g.time_s) || !Array.isArray(g.pixels))
        throw Error(item.source + ' / ' + item.id + ': invalid plan_points');
      const unidentified = !Number.isInteger(g.frame);
      const found = unidentified ? [] : frameCameras(cameras, g.clip, g.time_s, g.frame);
      // Use the aligned track for the inventory, falling back to a solve of the same exposure.
      const tracked = found.filter((c) => c.track_clip);
      let matches = tracked.length ? tracked : found;
      if (
        matches.length > 1 &&
        (Number.isInteger(g.frame) || new Set(matches.map((c) => c.frame_file)).size === 1)
      ) {
        matches = [...matches]
          .sort((a, b) => (a.quality.median_cm ?? Infinity) - (b.quality.median_cm ?? Infinity))
          .slice(0, 1);
      }
      if (matches.length !== 1) {
        addNeed(
          clipID(g.clip),
          g.time_s,
          unidentified ? 'exposure unverified' : matches.length ? 'ambiguous solves' : 'no solved frame',
          item.id,
          g
        );
        continue;
      }
      const c = matches[0];
      item.observations.push(contactObservation(c, g, item.source, (px) => floorContact(c, px, z)));
    }
  }
  const inventory = items.slice(),
    placements = new Map();
  for (const c of cameras) {
    const label = labels.get(c.id);
    if (!label) continue;
    posed(c);
    for (const o of label.objects) {
      if (!Array.isArray(o.contacts)) continue;
      const source = 'spec/placement/' + c.id + '.json',
        k = key(o.id);
      const obs = contactObservation(c, { pixels: o.contacts, on: o.on }, source, (px) => {
        const hit = castBlender(model, c, px, c.width, c.height, o.on);
        // A generic floor ray through an opening can land a storey below. Keep named supports as labelled.
        return hit && o.on === 'floor' && Math.abs(hit[2] - z) > 0.15 ? null : hit;
      });
      const matches = inventory.filter((i) => key(i.id) === k || key(i.model?.node) === k);
      const unique = matches.filter((i) => matches.filter((j) => j.source === i.source).length === 1);
      if (unique.length) for (const item of unique) item.observations.push(obs);
      else {
        if (!placements.has(k))
          placements.set(k, {
            id: o.id,
            kind: labelKind(k),
            source: 'placement',
            model: {
              node: o.id.startsWith('missing:') ? null : o.id,
              status: o.id.startsWith('missing:') ? 'missing' : null
            },
            observations: []
          });
        placements.get(k).observations.push(obs);
      }
    }
  }
  items.push(...placements.values());
  const byCamera = new Map(cameras.map((c) => [c.id, c]));
  const results = items.map((item) => {
    const candidates = (item.model?.candidate_nodes ?? []).filter((n) => resolveNode(nodes, n));
    const modelId = item.model?.node || (candidates.length === 1 ? candidates[0] : item.id),
      node = resolveNode(nodes, modelId);
    let center = null,
      modelFound = Boolean(node),
      boxUsed = false;
    const points = [],
      matched = [],
      checkedPoints = [],
      checkedMatches = [];
    for (const obs of item.observations) {
      const xyz = obs.world_xyz_m.filter(Boolean),
        c = byCamera.get(obs.camera);
      posed(c);
      const sheet = outlines.get(c.id);
      const box = sheet?.glbSha256 === sha ? sheet.objects.find((o) => o.name === key(modelId))?.world : null;
      const shape = outline(node, box);
      if (shape) {
        center = shape.center;
        modelFound = true;
        boxUsed ||= !node;
      }
      const q = nearestModelPoints(shape, xyz);
      obs.model_contacts_xy_m = q.map((p) => p.map((v) => round(v)));
      points.push(...xyz);
      matched.push(...q);
      if (obs.camera_status === 'checked') {
        checkedPoints.push(...xyz);
        checkedMatches.push(...q);
      }
    }
    if (!center && node) center = outline(node)?.center;
    const valid = checkedPoints.length > 0,
      selected = valid ? checkedPoints : points,
      corresponding = valid ? checkedMatches : matched;
    const metric = comparison(
      selected,
      corresponding.length === selected.length ? corresponding : [],
      center
    );
    const extra = item.model?.status === 'extra' && !points.length;
    const status =
      item.model?.status === 'extra' && points.length
        ? 'conflicting footage evidence'
        : extra
          ? 'not in footage'
          : !modelFound
            ? item.model?.status === 'missing' || item.model?.node || item.id.startsWith('missing:')
              ? 'missing in model'
              : 'model node unspecified'
            : !points.length
              ? 'no measured footage contacts'
              : !valid
                ? 'provisional contacts'
                : 'measured';
    return {
      id: item.id,
      kind: item.kind,
      source: item.source,
      inventory_model: item.model ?? null,
      model_node: modelFound ? modelId : null,
      model_geometry: boxUsed ? 'placement component bounding box' : node ? 'mesh' : null,
      status,
      comparison_controls: valid ? 'checked only' : points.length ? 'unchecked or flagged' : null,
      ...metric,
      evidence: item.evidence ?? [],
      plan_points: item.plan_points ?? [],
      observations: item.observations
    };
  });
  for (const b of boundary) {
    const item = results.find((i) => i.source === b.source && i.id === b.wall);
    b.segments =
      item?.observations
        .filter((o) => o.source === item.source && o.world_xyz_m.filter(Boolean).length >= 2)
        .map((o) => ({ camera: o.camera, camera_status: o.camera_status, points: o.world_xyz_m })) ?? [];
  }
  const cloud = cloudDensity(root, tracks, floor, z);
  const mergedPath = join(root, 'spec/inventory', floor + '.json');
  const position_state =
    !draftsOnly && existsSync(mergedPath) ? (readJSON(mergedPath).positions ?? null) : null;
  const report = {
    floor,
    position_state,
    coordinates: 'Blender metres, east +X, north +Y, up +Z',
    model: file,
    model_sha256: sha,
    floor_z_m: round(z),
    section_z_m: round(z + 1),
    section_segments: lines.length,
    inventory_files: files,
    inventory_state: !files.length
      ? 'awaiting inventory'
      : files.includes('spec/inventory/' + floor + '.json')
        ? 'reconciled'
        : 'independent drafts',
    comparison:
      'XY centroids of observed contacts and their nearest points on same-height model contours. Direction is model to footage. Max contact offset exposes local mismatches. Unchecked or flagged observations are provisional.',
    cameras,
    exposure_matches,
    cloud: cloud.summary,
    needs_camera: [...needs.values()],
    boundary,
    items: results
  };
  return { report, lines, density: cloud.bins };
}

export async function writePlan(root, floor) {
  const { report, lines, density } = await buildPlan(root, floor);
  const dir = join(root, 'review/audit');
  mkdirSync(dir, { recursive: true });
  const base = join(dir, floor + '-plan');
  const png = renderPlan(report, lines, density);
  for (const [ext, data] of [
    ['png', png],
    ['json', JSON.stringify(report, null, 2) + '\n']
  ]) {
    const tmp = base + '.' + process.pid + '.' + ext;
    writeFileSync(tmp, data);
    renameSync(tmp, base + '.' + ext);
  }
  return { report, base: relative(root, base) };
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  if (process.argv.length !== 3) {
    console.error('usage: node tools/audit/plan.mjs <' + floors.join('|') + '>');
    process.exitCode = 2;
  } else {
    const { report: r, base } = await writePlan(project, process.argv[2]);
    console.log(
      base +
        ' (.png, .json) — ' +
        r.inventory_state +
        ', ' +
        r.items.length +
        ' items, ' +
        r.cameras.length +
        ' cameras, ' +
        r.needs_camera.length +
        ' frames need a solve.'
    );
  }
}
