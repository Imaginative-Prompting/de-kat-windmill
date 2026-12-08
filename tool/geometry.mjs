// A project supplies its scene/rig inspection code. Every published report names the
// model it actually inspected; a diagnostic can never turn into a passing gate.
import { createHash } from 'node:crypto';
import { mkdtemp, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const sha = async path => createHash('sha256').update(await readFile(path)).digest('hex');

async function main() {
  const rawArgs = process.argv.slice(2);
  const legacyPxGate = rawArgs.includes('--legacy-px-gate');
  const [projectDir, work, stage, selection = '', mode = 'full'] = rawArgs.filter(a => a !== '--legacy-px-gate');
  const config = JSON.parse(await readFile(join(projectDir, 'geometry.json'), 'utf8'));
  const model = resolve(projectDir, config.model);
  const source = resolve(projectDir, config.sourceModel);
  const adapter = resolve(projectDir, config.adapter);
  const [modelSHA, sourceSHA, adapterSHA] = await Promise.all([sha(model), sha(source), sha(adapter)]);
  const base = join(work, stage, selection || 'scene');
  await mkdir(base, {recursive:true});
  const staging = await mkdtemp(join(base, '.running-'));
  const output = join(base, 'run-' + staging.split('.running-').at(-1));
  try {
    const { inspect } = await import(pathToFileURL(adapter));
    const start = performance.now();
    const r = await inspect({ stage, selection, mode, legacyPxGate, model, source, modelSHA, sourceSHA,
                              config, projectDir, output:staging });
    if (!['pass','fail','incomplete','diagnostic'].includes(r.verdict) ||
        r.model_sha256 !== modelSHA || !Number.isInteger(r.samples) || r.samples < 0 ||
        (r.verdict === 'pass' && (!r.samples || mode !== 'full'))) {
      throw Error('Inspector returned an invalid verdict, sample count or model identity');
    }
    if (await sha(model) !== modelSHA || await sha(source) !== sourceSHA || await sha(adapter) !== adapterSHA) {
      throw Error('Model, source or adapter changed during inspection; rerun');
    }
    await writeFile(join(staging,'gate.json'), JSON.stringify({stage, selection, mode, source_sha256:sourceSHA,
      adapter_sha256:adapterSHA, elapsed_s:(performance.now()-start)/1000, ...r},null,2)+'\n');
    await rename(staging,output);
    console.log(`${stage}: ${r.verdict}; ${r.samples} samples; ${join(output,'gate.json')}`);
    if (r.verdict !== 'pass') process.exitCode = 1;
  } finally {
    await rm(staging, {recursive:true, force:true});
  }
}
main().catch(e=>{console.error(e.message);process.exitCode=1;});
