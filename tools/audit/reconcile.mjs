#!/usr/bin/env node
// node tools/audit/reconcile.mjs <floor> — retain both independent inventories for human adjudication.
import { existsSync, mkdirSync, renameSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { spawnSync } from 'node:child_process';
import { buildPlan, inventories, project } from './plan.mjs';
import { round, meanXY } from './geometry.mjs';
import { readJSON } from './cameras.mjs';

const clean = (s) =>
  String(s ?? '')
    .trim()
    .toLowerCase();
const stop = new Set(
  'the a an of and or in at to from on by where towards part obj gf ground floor above below left right side seen with wall door window cabinet machine prop sign board extra present missing number item north south east west frame view model footage'.split(
    ' '
  )
);
function tokens(s) {
  return new Set(
    (clean(s).match(/[\p{L}\d]+/gu) ?? [])
      .map((w) => w.replace(/s$/, ''))
      .filter((w) => w.length > 1 && !stop.has(w))
  );
}

function signals(a, b, weights) {
  const kinds = [a.kind, b.kind].sort().join('/');
  const panel =
    kinds === 'board/wall' &&
    /panel|numbered.wall/i.test(a.id + ' ' + b.id + ' ' + a.description + ' ' + b.description);
  if (a.kind !== b.kind && !['board/sign', 'cabinet/display-case', 'machine/prop'].includes(kinds) && !panel)
    return null;
  const shared = [...a.terms].filter((x) => b.terms.has(x));
  const sum = (s) => [...s].reduce((n, t) => n + (weights.get(t) ?? 0), 0);
  const lexical = sum(shared) / Math.max(1, Math.min(sum(a.terms), sum(b.terms)));
  const overlaps = [];
  for (const ae of a.evidence_frames) {
    const be = b.evidence_frames.filter((e) => e.clip === ae.clip);
    for (const e of be) {
      if (
        ae.frame != null &&
        e.frame != null &&
        ae.frame <= (e.end_frame ?? e.frame) &&
        e.frame <= (ae.end_frame ?? ae.frame)
      ) {
        overlaps.push({ clip: e.clip, frame: Math.max(ae.frame, e.frame) });
        break;
      }
      if (
        (ae.frame == null || e.frame == null) &&
        ae.time_s != null &&
        e.time_s != null &&
        ae.time_s <= (e.end_s ?? e.time_s) &&
        e.time_s <= (ae.end_s ?? ae.time_s)
      ) {
        overlaps.push({ clip: e.clip, time_s: Math.max(ae.time_s, e.time_s), frame: null });
        break;
      }
    }
  }
  const d = a.xy && b.xy ? Math.hypot(a.xy[0] - b.xy[0], a.xy[1] - b.xy[1]) : null;
  const node = a.model?.node && a.model.node === b.model?.node && a.model.node.startsWith('obj:');
  const close = d != null && d <= 0.5;
  if (!node && !close && !overlaps.length) return null;
  // Co-visibility alone is weak: doors, windows and cabinets commonly share a shot.
  if (!node && !(close && (lexical > 0.1 || overlaps.length)) && !(overlaps.length && lexical >= 0.26))
    return null;
  const score =
    (node ? 0.55 : 0) + (close ? 0.48 * (1 - d) : 0) + (overlaps.length ? 0.3 : 0) + lexical * 0.7;
  return {
    a: a.id,
    b: b.id,
    score: round(score),
    same_object_node: !!node,
    distance_m: d == null ? null : round(d),
    shared_evidence: overlaps,
    shared_terms: shared.sort(),
    lexical: round(lexical)
  };
}

export function matchInventories(a, b, groups = []) {
  const all = [...a, ...b],
    freq = new Map();
  for (const i of all) {
    i.terms = tokens(i.id + ' ' + i.description);
    for (const t of i.terms) freq.set(t, (freq.get(t) ?? 0) + 1);
  }
  const weights = new Map([...freq].map(([w, n]) => [w, Math.log(1 + all.length / n)]));
  const pairs = a
    .flatMap((x) => b.map((y) => signals(x, y, weights)).filter(Boolean))
    .sort((p, q) => q.score - p.score);
  const matched = [],
    usedA = new Set(),
    usedB = new Set();
  for (const [canonical, ...members] of groups) {
    const ids = new Set([canonical, ...members]);
    const aa = a.filter((i) => ids.has(i.id)),
      bb = b.filter((i) => ids.has(i.id));
    if (!aa.length || !bb.length) continue;
    for (const x of aa)
      for (const y of bb) {
        const p = pairs.find((q) => q.a === x.id && q.b === y.id) ?? {
          a: x.id,
          b: y.id,
          distance_m: x.xy && y.xy ? round(Math.hypot(x.xy[0] - y.xy[0], x.xy[1] - y.xy[1])) : null
        };
        matched.push({ ...p, canonical, decision: 'reviewed group' });
        usedA.add(x.id);
        usedB.add(y.id);
      }
  }
  // Require both sides to prefer the pairing; flag ambiguous or split/grouped inventory entries.
  for (const p of pairs) {
    if (usedA.has(p.a) || usedB.has(p.b)) continue;
    const alternatives = pairs.filter(
      (q) => q !== p && !usedA.has(q.a) && !usedB.has(q.b) && (q.a === p.a || q.b === p.b)
    );
    if (alternatives.some((q) => q.score > p.score - 0.055)) continue;
    matched.push(p);
    usedA.add(p.a);
    usedB.add(p.b);
  }
  const only = (rows, used, side) =>
    rows
      .filter((i) => !used.has(i.id))
      .map((i) => ({ id: i.id, candidates: pairs.filter((p) => p[side] === i.id).slice(0, 3) }));
  return { matched, a_only: only(a, usedA, 'a'), b_only: only(b, usedB, 'b') };
}

const cell = (s) =>
  String(s ?? '—')
    .replaceAll('|', '\\|')
    .replaceAll('\n', ' ');
const fileLink = (path) => (path ? '[crop](<' + path + '>)' : '—');
function refs(item) {
  const refs = item.evidence_frames;
  if (!refs.length) return 'No footage cited';
  // Keep the Markdown table scan-friendly; the item appendix and JSON preserve all evidence.
  const r = item.thumbnail_evidence ?? refs[0];
  if (!r.clip) return 'Model only';
  return (
    r.clip +
    ' ' +
    (r.frame == null ? 'ordinal unresolved' : 'f' + r.frame) +
    (r.pts_s != null ? ' @ ' + round(r.pts_s, 4) + ' s' : r.time_s != null ? ' @ ' + r.time_s + ' s' : '')
  );
}

function markdown(r) {
  const a = new Map(r.a.map((i) => [i.id, i])),
    b = new Map(r.b.map((i) => [i.id, i]));
  const out = [
    '# ' + r.floor + ' inventory reconciliation',
    '',
    r.matched.length +
      ' candidate pairs · ' +
      r.a_only.length +
      ' A-only · ' +
      r.b_only.length +
      ' B-only. Both source inventories remain independent.',
    '',
    'Positions are means of each pass’s own measured contacts. Nominal time overlaps are identified separately from verified exposure overlaps. Ambiguous candidates remain in the one-pass lists. The JSON contains every evidence reference, metric and crop source.',
    '',
    '## Matched pairs',
    '',
    '| A | B | Position difference | Differences to judge | Evidence |',
    '|---|---|---:|---|---|'
  ];
  for (const p of r.matched) {
    const x = a.get(p.a),
      y = b.get(p.b);
    out.push(
      '| ' +
        cell(x.id) +
        ' | ' +
        cell(y.id) +
        ' | ' +
        (p.distance_m == null ? 'unmeasured' : round(p.distance_m * 100, 1) + ' cm') +
        ' | ' +
        cell(p.differences.join(' · ') || 'none recorded') +
        ' | A ' +
        fileLink(x.thumbnail) +
        ' · B ' +
        fileLink(y.thumbnail) +
        ' |'
    );
  }
  for (const [title, rows, dict] of [
    ['A-only', r.a_only, a],
    ['B-only', r.b_only, b]
  ]) {
    out.push(
      '',
      '## ' + title,
      '',
      '| Item | Description | Evidence frame | Thumbnail | Other possible IDs |',
      '|---|---|---|---|---|'
    );
    for (const row of rows) {
      const x = dict.get(row.id);
      out.push(
        '| ' +
          cell(x.id) +
          ' | ' +
          cell(x.description) +
          ' | ' +
          cell(refs(x)) +
          ' | ' +
          fileLink(x.thumbnail) +
          ' | ' +
          cell(row.candidates.map((p) => (dict === a ? p.b : p.a)).join(', ')) +
          ' |'
      );
    }
  }
  out.push(
    '',
    '## Boundaries',
    '',
    'Rows follow each pass’s own order.',
    '',
    '| A wall | A beyond | B wall | B beyond |',
    '|---|---|---|---|'
  );
  for (let i = 0; i < Math.max(r.boundary.a.length, r.boundary.b.length); i++) {
    const x = r.boundary.a[i],
      y = r.boundary.b[i];
    out.push('| ' + [x?.wall, x?.beyond, y?.wall, y?.beyond].map(cell).join(' | ') + ' |');
  }
  return out.join('\n') + '\n';
}

export async function reconcile(root, floor) {
  const { report: plan, lines } = await buildPlan(root, floor, { draftsOnly: true });
  const inputs = inventories(root, floor, true);
  if (inputs.files.length !== 2) throw Error('Both independent inventory drafts are required for ' + floor);
  const out = join(root, 'review/audit');
  mkdirSync(out, { recursive: true });
  const items = inputs.items.map((i) => {
    const pi = plan.items.find((x) => x.source === i.source && x.id === i.id);
    const own = pi.observations
      .filter((o) => o.source === i.source)
      .flatMap((o) => o.world_xyz_m.filter(Boolean));
    return {
      id: i.id,
      source: i.source,
      kind: i.kind,
      description: i.description,
      model: i.model,
      size: i.size_m ?? i.size ?? null,
      evidence: i.evidence ?? [],
      plan_points: pi.plan_points,
      xy: meanXY(own)?.map((v) => round(v)) ?? null,
      model_xy: pi.model_xy_m
    };
  });
  const crops = spawnSync('python3', [join(import.meta.dirname, 'evidence.py'), root, floor], {
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
    env: { ...process.env, OPENBLAS_NUM_THREADS: '1', PYTHONDONTWRITEBYTECODE: '1' },
    input: JSON.stringify({
      items,
      lines,
      cameras: plan.cameras.filter((c) => !c.track_clip),
      exposure_matches: plan.exposure_matches
    })
  });
  if (crops.status !== 0) throw Error(crops.stderr || crops.error);
  const resolved = JSON.parse(crops.stdout),
    a = resolved.filter((x) => x.source === inputs.files[0]),
    b = resolved.filter((x) => x.source === inputs.files[1]);
  const decisions = join(root, 'tools/audit', floor + '-decisions.json');
  const match = matchInventories(a, b, existsSync(decisions) ? readJSON(decisions).groups : []);
  for (const p of match.matched) {
    const x = a.find((i) => i.id === p.a),
      y = b.find((i) => i.id === p.b);
    p.differences = [];
    if (x.model?.status !== y.model?.status)
      p.differences.push('Status: A ' + x.model?.status + ', B ' + y.model?.status);
    if (clean(x.size) !== clean(y.size))
      p.differences.push(
        'Size descriptions: A ' + (x.size ?? 'unspecified') + ' / B ' + (y.size ?? 'unspecified')
      );
    if (p.distance_m > 0.5) p.differences.push('Position differs by ' + round(p.distance_m * 100, 1) + ' cm');
  }
  for (const i of resolved) delete i.terms;
  const r = {
    floor,
    model_sha256: plan.model_sha256,
    inventory_files: inputs.files,
    ...match,
    a,
    b,
    boundary: Object.fromEntries(
      ['a', 'b'].map((k, i) => [k, inputs.boundary.filter((b) => b.source === inputs.files[i])])
    )
  };
  const stem = join(out, floor + '-reconcile');
  for (const [ext, data] of [
    ['json', JSON.stringify(r, null, 2) + '\n'],
    ['md', markdown(r)]
  ]) {
    const tmp = stem + '.' + process.pid + '.' + ext;
    writeFileSync(tmp, data);
    renameSync(tmp, stem + '.' + ext);
  }
  return r;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  if (process.argv.length !== 3) {
    console.error('usage: node tools/audit/reconcile.mjs <floor>');
    process.exitCode = 2;
  } else {
    const r = await reconcile(project, process.argv[2]);
    console.log(
      r.floor +
        ': ' +
        r.matched.length +
        ' pairs, ' +
        r.a_only.length +
        ' A-only, ' +
        r.b_only.length +
        ' B-only'
    );
  }
}
