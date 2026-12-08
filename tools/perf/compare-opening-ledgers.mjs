// Reconcile the original gate's category totals against a cold rerun with per-path evidence.
// node tools/perf/compare-opening-ledgers.mjs TRACK REPORT_A REPORT_B TRACE_A TRACE_B OUT
import { readFileSync, writeFileSync } from "node:fs";

const [track, reportA, reportB, traceA, traceB, out] = process.argv.slice(2);
if (!out) throw new Error("Expected TRACK REPORT_A REPORT_B TRACE_A TRACE_B OUT");
const json = file => JSON.parse(readFileSync(file));
function collect(reportFile, traceFile) {
  const report=json(reportFile), trace=json(traceFile);
  const saved=report.browserResults.webkit.openingLoads.find(o=>o.trackId===track);
  if (!saved?.reveal || trace.timingMeta.actualTrack!==track || trace.mbps!==report.budget.openingBandwidthMbps ||
      trace.plan.modelSha256!==report.release.model.sha256 || trace.rttMs!==0) {
    throw new Error("Incompatible opening measurements");
  }
  const paths=new Map();
  const cutoff=trace.timingMeta.revealedAt;
  for(const r of trace.requests) {
    if(typeof r.byReveal!=="boolean")throw new Error("Trace lacks an exact reveal boundary for "+r.path);
    if(!r.byReveal)continue;
    const entry=paths.get(r.path)??{bytes:0,category:r.category};
    entry.bytes+=r.bytes;paths.set(r.path,entry);
  }
  return {sha:report.release.model.sha256,saved,plan:trace.plan,cutoff,paths};
}
const a=collect(reportA,traceA), b=collect(reportB,traceB);
const categories={}, changes=[], texGroups={};
for(const path of new Set([...a.paths.keys(),...b.paths.keys()])) {
  const old=a.paths.get(path), current=b.paths.get(path), category=(current??old).category;
  const delta=(current?.bytes??0)-(old?.bytes??0);
  categories[category]=(categories[category]??0)+delta;
  if(delta)changes.push({path,category,before:old?.bytes??0,after:current?.bytes??0,delta});
  if(category==="textures-phone"){
    const material=path.split("/")[2];
    texGroups[material]=(texGroups[material]??0)+delta;
  }
}
const summary=x=>({model:x.sha,original:x.saved.reveal,allReady:x.saved.allReady,
  tracedBytes:[...x.paths.values()].reduce((n,v)=>n+v.bytes,0),tracedMs:x.cutoff,
  slots:x.plan.slots,firstFileCount:x.plan.files.length,areas:x.plan.areas,witnesses:x.plan.witnesses,eye:x.plan.eye});
const plus=(before,after)=>after.filter(x=>!before.includes(x));
const data={track,before:summary(a),after:summary(b),slotChanges:{added:plus(a.plan.slots,b.plan.slots),removed:plus(b.plan.slots,a.plan.slots)},
  firstFileChanges:{added:plus(a.plan.files,b.plan.files),removed:plus(b.plan.files,a.plan.files)},
  categoryChanges:Object.entries(categories).map(([category,traced])=>{
    const original=(b.saved.reveal.byCategory[category]??0)-(a.saved.reveal.byCategory[category]??0);
    return {category,original,traced,residual:traced-original};
  }),textureGroups:Object.entries(texGroups).filter(([,d])=>d).sort((x,y)=>y[1]-x[1]),
  paths:changes.sort((x,y)=>Math.abs(y.delta)-Math.abs(x.delta))};
writeFileSync(out,JSON.stringify(data,null,2)+"\n");
console.log("Original / traced:",a.saved.reveal.bytes,data.before.tracedBytes,"->",b.saved.reveal.bytes,data.after.tracedBytes);
console.log("Areas:",a.plan.areas,"->",b.plan.areas,"; slot changes:",JSON.stringify(data.slotChanges));
console.table(data.categoryChanges);
