// Stage 8 (Tour): validate designated camera tracks, independent look limits, labels and evidence provenance.
// Works standalone on JSON track/content files for any new space, or through a project-owned Node adapter.
import { createHash } from 'node:crypto';
import { mkdtemp, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const sha = async (path) => createHash('sha256').update(await readFile(path)).digest('hex');
const finite = (n) => typeof n === 'number' && Number.isFinite(n);
const vec3 = (p) => Array.isArray(p) && p.length === 3 && p.every(finite);

function validateTracks(tracks, captions, parts, languages) {
  const issues = [];
  if (!Array.isArray(tracks) || tracks.length === 0) {
    issues.push('Define at least one camera track');
    return { issues, sections: {}, special_tracks: [] };
  }
  const seen = new Set();
  const sections = {};
  const specialTracks = [];
  for (const t of tracks) {
    const id = t?.id;
    if (typeof id !== 'string' || !id.trim()) {
      issues.push('Track missing non-empty id');
      continue;
    }
    if (seen.has(id)) issues.push(`Duplicate track id ${id}`);
    seen.add(id);
    if (typeof t.section !== 'string' || !t.section.trim()) issues.push(`${id}: missing section`);
    else sections[t.section] = (sections[t.section] ?? 0) + 1;
    if (typeof t.label !== 'string' || !t.label.trim()) issues.push(`${id}: missing label`);
    if (!['loop', 'path'].includes(t.kind)) issues.push(`${id}: kind must be loop or path`);
    const minPts = t.kind === 'loop' ? 3 : 2;
    if (!Array.isArray(t.points) || t.points.length < minPts || !t.points.every(vec3)) {
      issues.push(`${id}: need at least ${minPts} finite 3D control points`);
    }
    if (!['target', 'along', 'orbit-centre'].includes(t.look?.mode)) {
      issues.push(`${id}: look.mode must be target, along or orbit-centre`);
    }
    if (!finite(t.yawLimit) || t.yawLimit < 0 || !finite(t.pitchLimit) || t.pitchLimit < 0) {
      issues.push(`${id}: invalid yawLimit or pitchLimit`);
    }
    if (!Array.isArray(t.fov) || t.fov.length !== 2 || !t.fov.every(finite) || !(0 < t.fov[0] && t.fov[0] <= t.fov[1] && t.fov[1] < 180)) {
      issues.push(`${id}: invalid fov range`);
    }
    if (!finite(t.start) || t.start < 0 || t.start > 1) issues.push(`${id}: start must be in [0, 1]`);
    if (!finite(t.driftSpeed)) issues.push(`${id}: invalid driftSpeed`);

    const isSpecial = t.section === 'special' || Boolean(t.insideMachine);
    if (isSpecial) specialTracks.push(id);

    const cap = captions?.[id];
    if (!cap) {
      issues.push(`${id}: missing tour caption/label entry`);
    } else {
      for (const lang of languages) {
        const entry = cap[lang];
        if (!entry || typeof entry.title !== 'string' || !entry.title.trim() ||
            typeof entry.text !== 'string' || !entry.text.trim()) {
          issues.push(`${id}: missing ${lang} caption title or text`);
        }
      }
      if (isSpecial && !cap.visitorAccessDisclosed) {
        const texts = languages.map((l) => String(cap[l]?.text ?? '')).join(' ');
        if (!/(cannot|can't|not|no access|inside|restricted|bezoekers[^.!?]*\bniet\b)/i.test(texts)) {
          issues.push(`${id}: special/inside-machine track must disclose non-visitor access`);
        }
      }
      if (Array.isArray(cap.partIds) && parts) {
        for (const pid of cap.partIds) {
          if (!Object.hasOwn(parts, pid)) issues.push(`${id}: caption references unknown part ${pid}`);
        }
      }
    }
  }
  if (parts) {
    for (const [pid, part] of Object.entries(parts)) {
      const conf = part?.confidence;
      const hasSource = Boolean(part?.source || (Array.isArray(part?.facts) && part.facts.length > 0));
      const validConf = ['record', 'measured', 'estimated'].includes(conf);
      if (!validConf && !hasSource) {
        issues.push(`part ${pid}: missing evidence confidence (record/measured/estimated) or source`);
      }
    }
  }
  return { issues, sections, special_tracks: specialTracks };
}

async function main() {
  const [projectDir, work, inputArg = ''] = process.argv.slice(2);
  const configPath = inputArg ? resolve(inputArg) : join(projectDir, 'tour.json');
  const config = JSON.parse(await readFile(configPath, 'utf8'));
  const configDir = resolve(configPath, '..');
  const model = resolve(configDir, config.model);
  const modelSHA = await sha(model);
  const languages = Array.isArray(config.languages) && config.languages.length ? config.languages : ['en'];
  const base = join(work, 'tour');
  await mkdir(base, { recursive: true });
  const staging = await mkdtemp(join(base, '.running-'));
  const output = join(base, 'run-' + staging.split('.running-').at(-1));
  try {
    const start = performance.now();
    let result;
    let adapterSHA = null;
    if (config.adapter) {
      const adapterPath = resolve(configDir, config.adapter);
      adapterSHA = await sha(adapterPath);
      const { inspectTour } = await import(pathToFileURL(adapterPath));
      result = await inspectTour({ model, modelSHA, projectDir, configDir, config, languages, output: staging });
      if (await sha(adapterPath) !== adapterSHA) throw Error('Tour adapter changed during inspection; rerun');
    } else {
      const tracksPath = resolve(configDir, config.tracks);
      const tracksDoc = JSON.parse(await readFile(tracksPath, 'utf8'));
      const tracks = Array.isArray(tracksDoc) ? tracksDoc : tracksDoc.tracks;
      const issues = [];
      if (tracksDoc.sha256 && tracksDoc.sha256 !== modelSHA) {
        issues.push(`Tracks baked for model ${tracksDoc.sha256.slice(0, 12)}, current model is ${modelSHA.slice(0, 12)}`);
      }
      let captions = null, parts = null;
      if (config.content) {
        const contentDoc = JSON.parse(await readFile(resolve(configDir, config.content), 'utf8'));
        captions = contentDoc.tracks ?? null;
        parts = contentDoc.parts ?? null;
      }
      result = { model_sha256: modelSHA, tracks, captions, parts, languages, issues, suite: null };
    }
    if (await sha(model) !== modelSHA) throw Error('Model changed during tour inspection; rerun');
    if (result.model_sha256 !== modelSHA) throw Error('Tour inspector returned a mismatched model SHA-256');
    const checked = validateTracks(result.tracks, result.captions, result.parts, result.languages ?? languages);
    const allIssues = [...(result.issues ?? []), ...checked.issues];
    const verdict = allIssues.length ? 'fail' : (result.tracks?.length ? 'pass' : 'incomplete');
    const report = {
      stage: 'tour',
      verdict,
      model_sha256: modelSHA,
      config_sha256: await sha(configPath),
      adapter_sha256: adapterSHA,
      elapsed_s: (performance.now() - start) / 1000,
      track_count: result.tracks?.length ?? 0,
      part_count: result.parts ? Object.keys(result.parts).length : 0,
      languages: result.languages ?? languages,
      sections: checked.sections,
      special_tracks: checked.special_tracks,
      suite: result.suite ?? null,
      issues: allIssues,
    };
    await writeFile(join(staging, 'tour.json'), JSON.stringify(report, null, 2) + '\n');
    await rename(staging, output);
    console.log(`tour: ${verdict}; ${report.track_count} tracks, ${report.part_count} parts, ${allIssues.length} issues; ${join(output, 'tour.json')}`);
    if (verdict !== 'pass') process.exitCode = 1;
  } finally {
    await rm(staging, { recursive: true, force: true });
  }
}
main().catch((e) => { console.error(e.message); process.exitCode = 1; });
