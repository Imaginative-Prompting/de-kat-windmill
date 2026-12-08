// De Kat package & release-8 loading adapter:
// - static mode (CPU, nice 10): GLB/tracks/gate/library/bake parity + WP-29 static phone budget.
// - live mode (inside: WP-29 live quiet WebKit perf & reveal budget + loading.mjs switch tour.
// - full mode (inside: live + release-8 swap-proof.mjs invisibility check.
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { gzipSync } from 'node:zlib';

const json = (p) => JSON.parse(readFileSync(p, 'utf8'));

export async function inspectPackage({ distReal, modelBuf, modelSHA, mode, budgetPath, configDir, config, output }) {
  const root = resolve(configDir, config.root);
  const issues = [];
  if (modelBuf.length < 20 || modelBuf.toString('ascii', 0, 4) !== 'glTF' || modelBuf.readUInt32LE(8) !== modelBuf.length) {
    issues.push('Shipped GLB failed header/length verification');
  }
  const modelGzipBytes = gzipSync(modelBuf, { level: 9 }).length;

  // 1. Shipped asset parity inside the frozen release directory.
  const tracksPath = join(distReal, config.tracksFile);
  let tracksSHA = null;
  if (!existsSync(tracksPath)) issues.push(`Missing ${config.tracksFile}`);
  else {
    const td = json(tracksPath);
    tracksSHA = td.sha256 ?? null;
    if (tracksSHA !== modelSHA) {
      issues.push(`tracks.json sha256 (${tracksSHA?.slice(0, 12)}) does not match shipped GLB (${modelSHA.slice(0, 12)})`);
    }
  }
  if (config.gateFile && !existsSync(join(distReal, config.gateFile))) {
    issues.push(`Missing derived gate zones ${config.gateFile}`);
  }
  const libPath = join(distReal, 'textures/library.json');
  if (!existsSync(libPath)) issues.push('Missing textures/library.json in release dist');

  // 2. WP-29 phone/loading budget check (static-only on CPU, or live quiet WebKit when mode !== 'static').
  const perfDir = join(output, 'perf');
  mkdirSync(perfDir, { recursive: true });
  const perfArgs = [join(root, 'tools/perf/check.mjs'), distReal, '--budget', budgetPath, '--out', perfDir, '--label', 'perf'];
  if (mode === 'static') perfArgs.push('--static-only');
  const perfProc = spawnSync(process.execPath, perfArgs, { cwd: root, encoding: 'utf8' });
  writeFileSync(join(output, 'perf.log'), (perfProc.stdout ?? '') + (perfProc.stderr ?? ''));
  const perfJson = join(perfDir, 'perf.json');
  let perfChecks = [];
  let releaseStats = null;
  if (!existsSync(perfJson)) {
    issues.push(`perf check did not write perf.json (exit ${perfProc.status ?? 'error'}); see perf.log`);
  } else {
    const pr = json(perfJson);
    releaseStats = {
      total_files: pr.release?.totalFiles ?? null,
      total_release_mb: pr.release?.totalReleaseBytes != null ? +(pr.release.totalReleaseBytes / 1_000_000).toFixed(2) : null,
      resident_texture_mb: pr.release?.residentTextureMemoryBytes != null ? +(pr.release.residentTextureMemoryBytes / 1_000_000).toFixed(2) : null,
      bake_shipped: pr.release?.bake?.shipped?.length ?? null,
    };
    const rawChecks = pr.gate?.checks ?? [];
    if (mode === 'static') {
      // In static-only mode, browser-measured download/reveal/rAF metrics (phone tier only) wait for --mode live.
      const liveOnly = new Set(['revealMB', 'revealSec', 'allReadySec', 'sessionTotalMB', 'trackP95RafMs']);
      perfChecks = rawChecks.map((c) => ({
        ...c,
        status: liveOnly.has(c.key) ? 'pending-live' : (c.pass ? 'pass' : 'breach'),
      }));
      for (const c of perfChecks) {
        if (c.status === 'breach') issues.push(`Static perf breach ${c.metric}: ${c.measured} ${c.unit} > ${c.limit} ${c.unit}`);
      }
    } else {
      perfChecks = rawChecks.map((c) => ({ ...c, status: c.pass ? 'pass' : 'breach' }));
      for (const c of perfChecks) {
        if (!c.pass) issues.push(`Live perf breach ${c.metric}: ${c.measured} ${c.unit} > ${c.limit} ${c.unit}`);
      }
      if (perfProc.status !== 0 && !issues.length) issues.push(`perf check exited ${perfProc.status}`);
    }
  }

  // 3. Release-8 loading & switch-tour check (live / full modes only).
  let loadingSummary = null;
  if (mode === 'live' || mode === 'full') {
    const loadDir = join(output, 'loading');
    mkdirSync(loadDir, { recursive: true });
    const lp = spawnSync(process.execPath, [join(root, 'app/tools/loading.mjs'), distReal, loadDir, '--mbps', '20'], {
      cwd: root,
      encoding: 'utf8',
    });
    writeFileSync(join(output, 'loading.log'), (lp.stdout ?? '') + (lp.stderr ?? ''));
    const lrPath = join(loadDir, 'report.json');
    if (lp.status !== 0 || !existsSync(lrPath)) {
      issues.push(`loading.mjs failed (exit ${lp.status ?? 'error'}); see loading.log`);
    } else {
      const lr = json(lrPath);
      const rev = lr.reveal ?? {};
      const all = lr.everything ?? {};
      const badSwitches = (lr.tour ?? []).filter((t) => t.newPrograms > 0 || t.newMaps > 0 || t.waited);
      const openingReady = Boolean(rev.openingReady);
      const fading = rev.fadingAtReveal ?? null;
      if (!openingReady || fading !== 0) {
        issues.push(`Opening reveal not clean (openingReady=${rev.openingReady}, fadingAtReveal=${fading})`);
      }
      if ((all.failed ?? 0) > 0) issues.push(`Failed texture/asset loads: ${all.failed}`);
      if (badSwitches.length) {
        issues.push(`Track switches compiled/fetched after load: ${badSwitches.map((t) => t.track).join(', ')}`);
      }
      if ((lr.errors ?? []).length) issues.push(`Browser errors during loading check: ${lr.errors.length}`);
      loadingSummary = {
        reveal_s: rev.seconds ?? null,
        reveal_mb: rev.MB ?? null,
        warm_s: rev.warmSeconds ?? null,
        programs_at_reveal: rev.programs ?? null,
        ready_at_reveal: openingReady,
        fading_at_reveal: fading,
        all_ready_s: all.seconds ?? null,
        all_ready_mb: all.MB ?? null,
        failed_slots: all.failed ?? 0,
        switches_checked: (lr.tour ?? []).length,
        clean_switches: (lr.tour ?? []).length - badSwitches.length,
      };
    }
  }

  // 4. Release-8 tier-swap invisibility proof (full mode only).
  let swapSummary = null;
  if (mode === 'full') {
    const swapDir = join(output, 'swap-proof');
    mkdirSync(swapDir, { recursive: true });
    const sp = spawnSync(process.execPath, [join(root, 'app/tools/swap-proof.mjs'), distReal, swapDir], {
      cwd: root,
      encoding: 'utf8',
    });
    writeFileSync(join(output, 'swap-proof.log'), (sp.stdout ?? '') + (sp.stderr ?? ''));
    const srPath = join(swapDir, 'report.json');
    if (sp.status !== 0 || !existsSync(srPath)) {
      issues.push(`swap-proof.mjs failed (exit ${sp.status ?? 'error'}); see swap-proof.log`);
    } else {
      const sr = json(srPath);
      const zooms = (sr.tracks ?? []).flatMap((t) => t.zooms.map((z) => ({ track: t.track, ...z })));
      const worstP99 = Math.max(0, ...zooms.map((z) => z.p99 ?? 0));
      const worstOver8 = Math.max(0, ...zooms.map((z) => z.over8 ?? 0));
      if (worstP99 > 8 || worstOver8 > 0.005) {
        issues.push(`Tier swap visible after reveal (worst p99=${worstP99}, over8=${(worstOver8 * 100).toFixed(3)}%)`);
      }
      swapSummary = { tracks: (sr.tracks ?? []).length, worst_p99: worstP99, worst_over8: worstOver8 };
    }
  }

  return {
    model_sha256: modelSHA,
    tracks_sha256: tracksSHA,
    model_bytes: modelBuf.length,
    model_gzip_bytes: modelGzipBytes,
    release: releaseStats,
    checks: perfChecks,
    loading: loadingSummary,
    swap_proof: swapSummary,
    live_pending: mode === 'static',
    live_command: 'python3 ../pipelines/lyric-video/tools/gpu.py run --kind parallel --who capture-tool-2 --label "windmill package live" -- node tool/capture.mjs tool/projects/de-kat package --mode live',
    issues,
    verdict: issues.length ? 'fail' : 'pass',
  };
}
