import { spawnSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const json = path => JSON.parse(readFileSync(path,'utf8'));
const save = (dir,name,r) => writeFileSync(join(dir,name),JSON.stringify(r,null,2)+'\n');
const moduleAt = path => import(pathToFileURL(path));
const positive = n => Number.isFinite(n) && n > 0;

export async function inspect({stage, selection, mode, legacyPxGate = false, model, source, modelSHA, output, projectDir, config}) {
  const root = resolve(projectDir,config.root);
  if (stage === 'placement') {
    const {placementCheck} = await moduleAt(join(root,'app/tools/placement/check.ts'));
    const r = await placementCheck(model,join(root,'spec/placement'),join(root,'review/placement'));
    save(output,'report.json',r);
    const samples = r.cameras.reduce((n,c)=>n+c.objects.length,0);
    return {model_sha256:modelSHA, samples, verdict:r.failures.length ? 'fail' : samples ? 'pass':'incomplete',
            solved:r.solved, labelled:r.labels, failures:r.failures.length};
  }
  if (stage === 'clash') {
    const p = spawnSync(process.execPath,[join(root,'app/tools/clash/check.mjs'),model,'--reference',source,
                        '--out',output,'--no-stills'],{stdio:'inherit'});
    if (p.error || p.status === null || !existsSync(join(output,'report.json'))) throw p.error ?? Error('Clash analysis did not finish');
    const r = json(join(output,'report.json'));
    const valid = r.stats.meshes>0 && r.stats.closed>0 && r.reference?.glb===source &&
      r.gears.length===4 && r.gears.every(g=>positive(g.minClearanceM)) &&
      r.cameras.length>0 && r.cameras.every(c=>c.ok && Number.isFinite(c.minClearanceM));
    return {model_sha256:r.sha256, samples:r.counts.motionStates, verdict:p.status===0 && valid?'pass':'fail',
            counts:r.counts, tracks:r.cameras.length, untested:r.notTested};
  }
  if (stage === 'floorplan') {
    const {buildPlan} = await moduleAt(join(root,'tools/audit/plan.mjs'));
    const {renderPlan} = await moduleAt(join(root,'tools/audit/render-plan.mjs'));
    const {report:r,lines,density} = await buildPlan(root,selection);
    save(output,'plan.json',r);
    writeFileSync(join(output,'plan.png'),renderPlan(r,lines,density));
    const walls = r.items.filter(i=>['wall','door'].includes(i.kind));
    const over = walls.filter(i=>i.status==='measured' && i.max_contact_offset_cm > 10);
    const missing = walls.filter(i=>i.status!=='measured' || !Number.isFinite(i.max_contact_offset_cm));
    const boundaryOpen = !r.boundary.length || r.boundary.some(b=>!b.segments.some(s=>s.camera_status==='checked'));
    return {model_sha256:r.model_sha256, samples:walls.length, verdict:over.length?'fail':
            !walls.length || r.inventory_state!=='reconciled' || r.needs_camera.length || missing.length || boundaryOpen?'incomplete':'pass',
            inventory:r.inventory_state, outside_tolerance:over.map(i=>i.id), missing_measurement:missing.map(i=>i.id),
            needs_camera:r.needs_camera.length, boundary_open:boundaryOpen};
  }
  if (stage !== 'reprojection') throw Error('Unknown geometry stage '+stage);
  const clip = /^IMG_(\d+)$/.exec(selection)?.[1];
  if (!clip) throw Error('Select a De Kat clip, e.g. IMG_2053');
  const anchors = mode==='anchors';
  if (!anchors && !existsSync(join(root,'local/track',clip,'keyframes.json'))) {
    return {model_sha256:modelSHA,samples:0,verdict:'incomplete',reason:'Awaiting selected world-space keyframes for '+selection};
  }
  const scorer = join(root,'tools/audit/reproject.mjs');
  if (![scorer,join(root,'tools/audit/score_edges.py')].every(p=>existsSync(p))) {
    return {model_sha256:modelSHA,samples:0,verdict:'incomplete',reason:'Install the plan lane edge scorer and its Python module'};
  }
  const {runReprojection} = await moduleAt(scorer);
  // The lane uses a fixed review/audit output. Give it a private root with the same
  // read-only evidence, so the tool cannot overwrite another lane's report or sheets.
  const view = mkdtempSync(join(tmpdir(),'de-kat-reprojection-'));
  try {
    for (const name of ['app','data','local','spec','blender']) symlinkSync(join(root,name),join(view,name));
    mkdirSync(join(view,'review/audit'),{recursive:true});
    symlinkSync(join(root,'review/placement'),join(view,'review/placement'));
    const {out,report:r} = await runReprojection(view,clip,{anchors, legacyPxGate});
    // Temp and working directory can be on separate volumes.
    cpSync(out,join(output,'edges'),{recursive:true});
    const verdict = ['pass','fail'].includes(r.verdict) ? r.verdict : 'incomplete';
    return {model_sha256:r.model_sha256,samples:r.frames.length,verdict:anchors?'diagnostic':verdict,
            edge_verdict:r.verdict, legacy_verdict:r.legacy_verdict ?? null,
            counts:r.counts, legacy_counts:r.legacy_counts ?? null,
            object_counts:r.object_counts ?? null, object_summary_counts:r.object_summary?.counts ?? null,
            masked_verdict:r.masked?.verdict ?? null,
            masked_counts:r.masked?.counts ?? null,
            masked_object_summary_counts:r.masked?.object_summary?.counts ?? null,
            masked_blur_dropped:r.masked?.blur_filter?.frames_dropped ?? null,
            masked_frames_with_people:r.masked?.person_mask?.frames_with_people ?? null,
            threshold:r.threshold};
  } finally {rmSync(view,{recursive:true,force:true});}
}
