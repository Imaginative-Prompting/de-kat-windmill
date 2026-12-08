// De Kat tour adapter: checks baked track parity against the pinned GLB, bilingual EN/NL labels,
// evidence-backed part catalogue, and the app's tour/content unit tests.
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export async function inspectTour({ modelSHA, configDir, config, languages, output }) {
  const root = resolve(configDir, config.root);
  const tracksPath = resolve(configDir, config.tracksFile);
  const issues = [];
  if (!existsSync(tracksPath)) {
    return { model_sha256: modelSHA, tracks: [], captions: null, parts: null, languages, issues: ['Missing baked tracks.json'], suite: null };
  }
  const baked = JSON.parse(readFileSync(tracksPath, 'utf8'));
  if (baked.sha256 !== modelSHA) {
    issues.push(`tracks.json sha256 (${baked.sha256?.slice(0, 12)}) does not match model (${modelSHA.slice(0, 12)})`);
  }
  const { trackCaptions } = await import(pathToFileURL(join(root, 'app/src/content/tracks.ts')));
  const { parts } = await import(pathToFileURL(join(root, 'app/src/content/parts.ts')));

  // Normalize De Kat parts to expose confidence/sources for the universal provenance check.
  const normParts = {};
  for (const [id, entry] of Object.entries(parts)) {
    const facts = entry.facts ?? [];
    normParts[id] = {
      confidence: entry.confidence ?? (facts[0]?.confidence ?? 'record'),
      facts,
      source: facts[0]?.source?.file ?? (entry.en?.what ? 'app/src/content/parts.ts' : null),
    };
  }

  const testFiles = [
    'src/tour/tracks.test.ts',
    'src/tour/tour-camera.test.ts',
    'src/tour/fence.test.ts',
    'src/tour/outside-track.test.ts',
    'src/content/tracks.test.ts',
    'src/content/parts.test.ts',
    'src/content/materials.test.ts',
  ].filter((f) => existsSync(join(root, 'app', f)));

  const proc = spawnSync(process.execPath, ['--test', ...testFiles], {
    cwd: join(root, 'app'),
    encoding: 'utf8',
  });
  writeFileSync(join(output, 'tour-tests.log'), (proc.stdout ?? '') + (proc.stderr ?? ''));
  if (proc.error || proc.status !== 0) {
    issues.push(`App tour/content test suite failed (exit ${proc.status ?? 'error'}); see tour-tests.log`);
  }

  return {
    model_sha256: modelSHA,
    tracks: baked.tracks ?? [],
    captions: trackCaptions,
    parts: normParts,
    languages,
    issues,
    suite: { files: testFiles, exit_code: proc.status ?? 1, log: 'tour-tests.log' },
  };
}
