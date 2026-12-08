// CPU rasterization via librsvg. All plot coordinates are in an undistorted east/north metric plane.
import { spawnSync } from 'node:child_process';
import { pixelRay } from '../../app/tools/placement/check.ts';

const palette = {
  wall: '#0072B2',
  door: '#D55E00',
  window: '#56B4E9',
  cabinet: '#009E73',
  'display-case': '#009E73',
  fence: '#E69F00',
  stair: '#CC79A7',
  machine: '#D55E00',
  sign: '#CC79A7',
  board: '#E69F00',
  lamp: '#0072B2',
  prop: '#0072B2'
};
const esc = (s) =>
  String(s)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');

export function renderPlan(r, lines, density) {
  const xyz = r.items.flatMap((i) => i.observations.flatMap((o) => o.world_xyz_m.filter(Boolean)));
  const points = [...lines.flat(), ...xyz, ...r.cameras.map((c) => c.pos)];
  if (!points.length) throw Error('Empty floor section and evidence');
  const extent = (k) => [
    Math.floor(Math.min(...points.map((p) => p[k]))) - 1,
    Math.ceil(Math.max(...points.map((p) => p[k]))) + 1
  ];
  const [west, east] = extent(0),
    [south, north] = extent(1);
  const plotW = 1080,
    plotH = 900,
    scale = Math.min(plotW / (east - west), plotH / (north - south));
  const x = (v) => +(54 + (plotW - (east - west) * scale) / 2 + (v - west) * scale).toFixed(2);
  const y = (v) => +(105 + (plotH - (north - south) * scale) / 2 + (north - v) * scale).toFixed(2);
  const xy = (p) => x(p[0]) + ',' + y(p[1]);
  const panel = 1180,
    width = 1670,
    height = Math.max(1090, 230 + r.items.length * 24);
  const svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="' +
      width +
      '" height="' +
      height +
      '" font-family="Helvetica,Arial,sans-serif"><rect width="100%" height="100%" fill="white"/>'
  ];
  const text = (a, b, s, n = 14, color = '#242424', weight = 400) =>
    svg.push(
      '<text x="' +
        a +
        '" y="' +
        b +
        '" font-size="' +
        n +
        '" fill="' +
        color +
        '" font-weight="' +
        weight +
        '">' +
        esc(s) +
        '</text>'
    );
  const path = (d, color, w, extra = '') =>
    svg.push(
      '<path d="' + d + '" fill="none" stroke="' + color + '" stroke-width="' + w + '" ' + extra + '/>'
    );
  const circle = (a, b, rad, fill) =>
    svg.push('<circle cx="' + a + '" cy="' + b + '" r="' + rad + '" fill="' + fill + '"/>');
  text(45, 48, 'De Kat   /   ' + r.floor.replaceAll('-', ' '), 33, '#202020', 600);
  text(
    46,
    77,
    'Model section at ' +
      r.section_z_m.toFixed(2) +
      ' m elevation   ·   ' +
      r.inventory_state +
      '   ·   ' +
      r.cameras.length +
      ' solved cameras',
    18
  );
  const grid = scale < 6 ? 5 : 1,
    major = grid * 5;
  for (let i = Math.ceil(west / grid) * grid; i <= east; i += grid) {
    path('M' + x(i) + ' ' + y(south) + 'V' + y(north), i % major ? '#eee' : '#c5c5c5', 1);
    if (!(i % major)) text(x(i) - 7, y(south) + 18, i, 12);
  }
  for (let i = Math.ceil(south / grid) * grid; i <= north; i += grid) {
    path('M' + x(west) + ' ' + y(i) + 'H' + x(east), i % major ? '#eee' : '#c5c5c5', 1);
    if (!(i % major)) text(x(west) - 32, y(i) + 4, i, 12);
  }
  for (const [key, count] of density) {
    const [a, b] = key.split(',').map((v) => Number(v) / 10);
    if (a < west || a > east || b < south || b > north) continue;
    svg.push(
      '<rect x="' +
        x(a) +
        '" y="' +
        y(b + 0.1) +
        '" width="' +
        Math.max(1, scale * 0.1) +
        '" height="' +
        Math.max(1, scale * 0.1) +
        '" fill="#009E73" opacity="' +
        Math.min(0.8, 0.12 + 0.15 * Math.log1p(count)) +
        '"/>'
    );
  }
  path(lines.map(([a, b]) => 'M' + xy(a) + 'L' + xy(b)).join(' '), '#858585', 1.45);
  const coordLine = (pts) => pts.map((p, i) => (i ? 'L' : 'M') + xy(p)).join(' ');
  // Keep gaps where a ray missed, including in boundary walls. Never close an unseen room.
  const runs = (pts) => {
    const a = [[]];
    for (const p of pts) {
      if (p) a.at(-1).push(p);
      else a.push([]);
    }
    return a.filter((s) => s.length);
  };
  for (const b of r.boundary)
    for (const s of b.segments)
      for (const segment of runs(s.points)) {
        path(coordLine(segment), '#000', 7, 'stroke-dasharray="10 5"');
      }
  for (const c of r.cameras) {
    const a = [x(c.pos[0]), y(c.pos[1])],
      length = c.track_clip ? 5 : 13;
    const ends = [0, c.width].map((u) => {
      const { dir } = pixelRay(c, u, c.height / 2, c.width, c.height),
        d = Math.hypot(dir.x, dir.z) || 1;
      return [a[0] + (length * dir.x) / d, a[1] + (length * dir.z) / d].join(',');
    });
    path(
      'M' + a + 'L' + ends[0] + 'L' + ends[1] + 'Z',
      '#222',
      c.track_clip ? 0.65 : 1.1,
      'opacity="' + (c.track_clip ? 0.25 : 0.8) + '"'
    );
  }
  const used = [];
  r.items.forEach((it, index) => {
    const color = palette[it.kind] ?? '#000',
      all = [];
    for (const o of it.observations)
      for (const seq of runs(o.world_xyz_m)) {
        all.push(...seq);
        path(coordLine(seq), color, 2.6, o.camera_status === 'checked' ? '' : 'stroke-dasharray="4 3"');
        for (const p of seq) circle(x(p[0]), y(p[1]), 2.8, color);
      }
    const id = index + 1;
    if (all.length) {
      const ax = x(all[0][0]),
        ay = y(all[0][1]);
      let bx = ax,
        by = ay;
      for (let k = 0; k < 150; k++) {
        const d = 13 + 4 * Math.sqrt(k),
          p = k * 2.39996;
        bx = ax + Math.cos(p) * d;
        by = ay + Math.sin(p) * d;
        if (used.every((q) => Math.hypot(q[0] - bx, q[1] - by) > 23)) break;
      }
      used.push([bx, by]);
      path('M' + ax + ',' + ay + 'L' + bx + ',' + by, color, 1);
      circle(bx, by, 10, 'white');
      text(bx - (id > 9 ? 7 : 4), by + 4, id, 12, '#111', 700);
    }
    const yy = 177 + index * 24;
    circle(panel + 6, yy - 5, 4, color);
    const pass = it.source.match(/inventory\/([ab])\//)?.[1];
    text(panel + 18, yy, id + '   ' + (pass ? pass.toUpperCase() + ' / ' : '') + it.id, 14);
  });
  text(panel, 116, 'Footage contacts', 21, '#222', 600);
  text(panel, 140, 'Item numbers match the map. Dashed marks are provisional.', 14);
  text(
    56,
    1045,
    'N ↑     E →     ·     Grid ' +
      grid +
      ' m     ·     Grey = model cut     ·     Triangles = cameras     ·     Black dashes = surveyed boundary',
    16
  );
  text(
    56,
    1070,
    r.boundary.length
      ? r.boundary.filter((b) => b.segments.length).length +
          ' of ' +
          r.boundary.length +
          ' boundary walls located'
      : 'Toured boundary awaits wall contacts',
    15
  );
  if (density.size) text(650, 1070, 'Green density = tracked points 0.2–2.0 m above floor', 15);
  svg.push('</svg>');
  const out = spawnSync('rsvg-convert', [], { input: svg.join('\n'), maxBuffer: 64 * 1024 * 1024 });
  if (out.error || out.status !== 0) throw Error('rsvg-convert: ' + (out.error?.message ?? out.stderr));
  return out.stdout;
}
