// Construct an inventory union from the reconciliation report. The CLI writes only the explicitly selected floor.
import { mkdirSync, renameSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { project } from './plan.mjs';
import { clipID, readJSON } from './cameras.mjs';

const unique = (values) => [...new Set(values)];
const rank = { present: 0, misplaced: 1, extra: 2, missing: 3 };
export function mergeInventory(root, r, positions = 'provisional') {
  const rows = [...r.a, ...r.b],
    groups = new Map(),
    groupsByID = new Map();
  const pass = (i) => (r.a.includes(i) ? 'a' : 'b');
  const scoped = (i) => pass(i) + '/' + i.id;
  for (const i of rows) {
    const k = scoped(i),
      g = new Set([k]);
    groupsByID.set(k, g);
  }
  for (const pair of r.matched) {
    const g = groupsByID.get('a/' + pair.a),
      other = groupsByID.get('b/' + pair.b);
    for (const id of other) {
      g.add(id);
      groupsByID.set(id, g);
    }
  }
  const canonicalByID = new Map(),
    items = [],
    conflicts = [];
  const originals = new Map(
    r.inventory_files.flatMap((file, index) =>
      readJSON(join(root, file)).items.map((i) => [(index ? 'b/' : 'a/') + i.id, i])
    )
  );
  const used = new Set();
  for (const row of rows) {
    const memberIDs = groupsByID.get(scoped(row));
    if (groups.has(memberIDs)) continue;
    const members = rows.filter((i) => memberIDs.has(scoped(i))),
      pairs = r.matched.filter((p) => memberIDs.has('a/' + p.a));
    let id = pairs.find((p) => p.canonical)?.canonical ?? members.find((i) => r.b.includes(i))?.id ?? row.id;
    const head = members.find((i) => i.id === id);
    if (used.has(id)) id = pass(head) + '-' + id;
    used.add(id);
    for (const key of memberIDs) canonicalByID.set(key, id);
    groups.set(memberIDs, id);
    const severity = [...members].sort(
      (a, b) => (rank[b.model?.status] ?? -1) - (rank[a.model?.status] ?? -1)
    );
    const status = severity[0].model?.status,
      statuses = unique(members.map((i) => i.model?.status));
    if (statuses.length > 1)
      conflicts.push({
        id,
        statuses: members.map((i) => ({ id: i.id, pass: pass(i), status: i.model?.status })),
        chosen: status
      });
    const evidence = [],
      plan_points = [];
    for (const i of members) {
      for (const e of i.evidence) {
        const from = i.evidence_frames.filter(
          (f) =>
            f.clip === clipID(e.clip) &&
            (e.times_s?.length ? e.times_s.includes(f.time_s) : f.time_s === (e.time_s ?? null))
        );
        evidence.push({
          ...e,
          source_pass: pass(i),
          source_id: i.id,
          frame_refs: from.map((f) => ({
            frame: f.frame,
            pts: f.pts ?? null,
            pts_s: f.pts_s,
            time_s: f.time_s,
            ...(f.end_frame != null
              ? { end_frame: f.end_frame, end_pts: f.end_pts ?? null, end_pts_s: f.end_pts_s }
              : {})
          }))
        });
      }
      for (const g of i.plan_points) plan_points.push({ ...g, source_pass: pass(i), source_id: i.id });
    }
    items.push({
      id,
      kind: head.kind,
      aliases: unique(members.map((i) => i.id)),
      description: head.description,
      relative_position: originals.get(scoped(head)).relative_position ?? null,
      size: head.size,
      evidence,
      plan_points,
      model: {
        ...severity[0].model,
        status,
        status_conflict: statuses.length > 1,
        candidate_nodes: unique(members.map((i) => i.model?.node).filter(Boolean))
      },
      positions,
      pass_positions: members.map((i) => ({ id: i.id, xy_m: i.xy })),
      sources: members.map((i) => ({
        pass: pass(i),
        id: i.id,
        kind: i.kind,
        description: i.description,
        size: i.size,
        relative_position: originals.get(scoped(i)).relative_position ?? null,
        model: i.model
      })),
      match_basis: pairs.map((p) => ({
        a: p.a,
        b: p.b,
        method: p.decision ?? 'candidate from reconciliation',
        distance_m: p.distance_m
      })),
      review: unique(pairs.flatMap((p) => p.differences))
    });
  }
  // A source may name an enclosure collectively rather than provide an inventoried wall id.
  // Retain that unresolved boundary reference for the review instead of fabricating a wall.
  const boundary = [];
  for (const [p, bs] of Object.entries(r.boundary))
    for (const b of bs) {
      const wall = canonicalByID.get(p + '/' + b.wall) ?? b.wall;
      const old = boundary.find((e) => e.wall === wall);
      const orig = { pass: p, wall: b.wall, beyond: b.beyond };
      if (old) {
        old.sources.push(orig);
        old.beyond = unique(old.sources.map((x) => x.beyond)).join(' / ');
      } else
        boundary.push({
          wall,
          beyond: b.beyond,
          sources: [orig],
          resolved: canonicalByID.has(p + '/' + b.wall)
        });
    }
  return {
    floor: r.floor,
    pass: 'merged',
    positions,
    source_files: r.inventory_files,
    model_sha256: r.model_sha256,
    status_policy:
      'Use the more severe source status (missing, extra, misplaced, present); retain every conflict for review.',
    status_conflicts: conflicts,
    boundary,
    items
  };
}

export function applyGroundDecision(doc) {
  const window = doc.items.find((i) => i.aliases.includes('gf-window-redroom-east-4x2'));
  if (!window) return;
  window.description =
    'Plain grid viewing window in the ENE wall of the Red Room. Dark looped Christmas garland hangs in front of it.';
  window.director_review =
    'Native IMG_2053 near 6.0 s: the dark loops belong to hanging garland. The two passes disagree about pane count.';
  const evidence = {
    clip: 'IMG_2053',
    time_s: 6.008333333333334,
    frame: 103,
    pts_s: 6.008333333333334,
    where: 'Dark loops in front of the Red Room ENE viewing window',
    source_pass: 'director'
  };
  window.evidence.push(evidence);
  doc.items.push({
    id: 'gf-prop-redroom-ene-hanging-garland',
    aliases: [],
    kind: 'prop',
    description: 'Dark looped Christmas garland suspended in front of the plain ENE viewing window.',
    relative_position: 'In front of ' + window.id,
    size: null,
    evidence: [evidence],
    plan_points: [],
    positions: doc.positions,
    model: {
      status: 'missing',
      node: null,
      note: 'The current dark loops are modelled as mullions; the garland needs its own hanging geometry.'
    },
    sources: [{ pass: 'director', evidence_frame: 103 }]
  });
}

export function retainDisputes(doc) {
  if (doc.floor === 'drive-floor') {
    const id = 'df-machine-stone-wheel-s-and-spindle-s';
    const s = doc.items.find((i) => i.id === id);
    const description =
      'Yellow and grey wrap on the south spindle. The north spindle has the all-grey wrap. Confirmed against asymmetric wall and stair landmarks and the placement gate.';
    const evidence = [
      { clip: 'IMG_2037', frame: 278, pts: 5564, time_s: 5564 / 600 },
      { clip: 'IMG_2052', frame: 1317, pts: 35559, time_s: 35559 / 600 },
      { clip: 'IMG_2052', frame: 1850, pts: 49950, time_s: 49950 / 600 }
    ];
    doc.resolved_disagreements = [
      {
        id,
        subject: 'Yellow spindle wrap',
        description,
        evidence,
        placement: 'spec/placement/df-2052-wrap-s.json',
        status: 'resolved'
      }
    ];
    s.review.push(description);
    return;
  }
  const cases = {
    stage: [
      'st-door-se-closed',
      'Second stage door',
      'Pass A and the model place the second door on flat 4. Pass B assigns it to flat 6. The overlay from the model build is pending.',
      null
    ]
  };
  const detail = cases[doc.floor];
  if (!detail) return;
  const [id, subject, description, evidence] = detail;
  const i = doc.items.find((i) => i.aliases.includes(id));
  if (!i) throw Error('Unresolved review item missing from ' + doc.floor + ': ' + id);
  const note = { id: i.id, subject, description, evidence, status: 'unresolved' };
  doc.open_disagreements = [note];
  i.review.push(description);
  i.identification = 'unresolved';
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const [floor, positions] = process.argv.slice(2);
  if (!floor || !['provisional', 'track-refined'].includes(positions))
    throw Error('usage: node tools/audit/merge-inventory.mjs <floor> provisional|track-refined');
  const r = readJSON(join(project, 'review/audit', floor + '-reconcile.json'));
  const d = mergeInventory(project, r, positions);
  if (floor === 'ground-floor') applyGroundDecision(d);
  retainDisputes(d);
  const dest = join(project, 'spec/inventory', floor + '.json'),
    tmp = dest + '.' + process.pid + '.tmp';
  mkdirSync(join(project, 'spec/inventory'), { recursive: true });
  writeFileSync(tmp, JSON.stringify(d, null, 2) + '\n');
  renameSync(tmp, dest);
  console.log(d.items.length + ' items, ' + d.status_conflicts.length + ' status conflicts. ' + dest);
}
