// Stage 9 (Package): verify shipped model fidelity/parity, phone/loading budgets, zero-pop-in reveal and track switches.
// Default mode is 'static' (CPU-only, safe outside the GPU queue). Use '--mode live' or '--mode full' inside a
// short ticket to run real quiet-browser reveal, switch and tier-swap checks.
import { createHash } from 'node:crypto';
import { existsSync, readdirSync, realpathSync, statSync } from 'node:fs';
import { mkdtemp, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { join, relative, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { gzipSync } from 'node:zlib';

const shaBuf = (buf) => createHash('sha256').update(buf).digest('hex');
const shaFile = async (p) => shaBuf(await readFile(p));

function walkFiles(root) {
  const out = [];
  const visit = (dir) => {
    for (const ent of readdirSync(dir, { withFileTypes: true })) {
      if (ent.name.startsWith('.')) continue;
      const full = join(dir, ent.name);
      if (ent.isDirectory()) visit(full);
      else if (ent.isFile()) out.push(full);
    }
  };
  visit(root);
  return out;
}

function verifyGlbHeader(buf) {
  if (buf.length < 20 || buf.toString('ascii', 0, 4) !== 'glTF') return 'Not a valid GLB header';
  const version = buf.readUInt32LE(4);
  const length = buf.readUInt32LE(8);
  if (version !== 2 || length !== buf.length) return `GLB version/length mismatch (v${version}, header ${length} vs ${buf.length})`;
  return null;
}

async function standaloneInspect({ distReal, modelPath, modelBuf, modelSHA, mode, budget, configDir, config }) {
  const issues = [];
  const headerErr = verifyGlbHeader(modelBuf);
  if (headerErr) issues.push(headerErr);
  if (!existsSync(join(distReal, 'index.html'))) issues.push('Missing index.html in release dist');
  if (config.tracksFile) {
    const tp = join(distReal, config.tracksFile);
    if (!existsSync(tp)) issues.push(`Missing tracks file ${config.tracksFile}`);
    else {
      const td = JSON.parse(await readFile(tp, 'utf8'));
      if (td.sha256 && td.sha256 !== modelSHA) {
        issues.push(`tracks.json sha256 (${td.sha256.slice(0, 12)}) differs from shipped GLB (${modelSHA.slice(0, 12)})`);
      }
    }
  }
  const files = walkFiles(distReal);
  const totalBytes = files.reduce((s, f) => s + statSync(f).size, 0);
  const modelGzipBytes = gzipSync(modelBuf, { level: 9 }).length;
  const sessionMB = totalBytes / 1_000_000;
  const checks = [];
  if (budget?.limits?.sessionTotalMB != null) {
    const pass = sessionMB <= budget.limits.sessionTotalMB;
    checks.push({ metric: 'distTotalMB', measured: +sessionMB.toFixed(2), limit: budget.limits.sessionTotalMB, unit: 'MB', pass });
    if (!pass) issues.push(`Total dist size ${sessionMB.toFixed(2)} MB exceeds sessionTotalMB limit ${budget.limits.sessionTotalMB} MB`);
  }
  if (mode !== 'static') {
    issues.push('Live browser loading/perf check requires a project adapter');
  }
  return {
    model_sha256: modelSHA,
    model_bytes: modelBuf.length,
    model_gzip_bytes: modelGzipBytes,
    dist_files: files.length,
    dist_bytes: totalBytes,
    checks,
    loading: null,
    swap_proof: null,
    issues,
    live_pending: mode === 'static',
    verdict: issues.length ? 'fail' : 'pass',
  };
}

async function main() {
  const [projectDir, work, mode = 'static', inputArg = ''] = process.argv.slice(2);
  if (!['static', 'live', 'full'].includes(mode)) throw Error(`Unsupported package mode: ${mode}`);
  const configPath = inputArg ? resolve(inputArg) : join(projectDir, 'delivery.json');
  const config = JSON.parse(await readFile(configPath, 'utf8'));
  const configDir = resolve(configPath, '..');
  const distPath = resolve(configDir, config.dist);
  if (!existsSync(distPath)) throw Error(`Release dist directory not found: ${distPath}`);
  const distReal = realpathSync(distPath);
  const modelPath = resolve(distReal, config.model);
  if (!existsSync(modelPath)) throw Error(`Shipped model not found: ${modelPath}`);
  const modelBuf = await readFile(modelPath);
  const modelSHA = shaBuf(modelBuf);
  const budgetPath = config.budget ? resolve(configDir, config.budget) : null;
  const budget = budgetPath ? JSON.parse(await readFile(budgetPath, 'utf8')) : null;
  const budgetSHA = budgetPath ? await shaFile(budgetPath) : null;

  const base = join(work, 'package', mode);
  await mkdir(base, { recursive: true });
  const staging = await mkdtemp(join(base, '.running-'));
  const output = join(base, 'run-' + staging.split('.running-').at(-1));
  try {
    const start = performance.now();
    let adapterSHA = null;
    let r;
    if (config.adapter) {
      const adapterPath = resolve(configDir, config.adapter);
      adapterSHA = await shaFile(adapterPath);
      const { inspectPackage } = await import(pathToFileURL(adapterPath));
      r = await inspectPackage({
        dist: distPath,
        distReal,
        modelPath,
        modelBuf,
        modelSHA,
        mode,
        budget,
        budgetPath,
        projectDir,
        configDir,
        config,
        output: staging,
      });
      if (await shaFile(adapterPath) !== adapterSHA) throw Error('Package adapter changed during inspection; rerun');
    } else {
      r = await standaloneInspect({ distReal, modelPath, modelBuf, modelSHA, mode, budget, configDir, config });
    }
    if (await shaFile(modelPath) !== modelSHA) throw Error('Shipped model changed during package inspection; rerun');
    if (r.model_sha256 !== modelSHA) throw Error('Package inspector returned mismatched model SHA-256');
    if (!['pass', 'fail', 'incomplete'].includes(r.verdict)) throw Error('Package inspector returned invalid verdict');

    const report = {
      stage: 'package',
      mode,
      release_dir: relative(projectDir, distReal) || distReal,
      config_sha256: await shaFile(configPath),
      budget_sha256: budgetSHA,
      adapter_sha256: adapterSHA,
      elapsed_s: (performance.now() - start) / 1000,
      ...r,
    };
    await writeFile(join(staging, 'package.json'), JSON.stringify(report, null, 2) + '\n');
    await rename(staging, output);
    console.log(`package (${mode}): ${report.verdict}; model ${modelSHA.slice(0, 12)} (${(r.model_gzip_bytes / 1_000_000).toFixed(2)} MB gz); ${(r.issues ?? []).length} issues; ${join(output, 'package.json')}`);
    if (report.verdict !== 'pass') process.exitCode = 1;
  } finally {
    await rm(staging, { recursive: true, force: true });
  }
}
main().catch((e) => { console.error(e.message); process.exitCode = 1; });
