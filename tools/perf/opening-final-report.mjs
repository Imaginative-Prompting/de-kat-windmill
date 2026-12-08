// Join the three independent gates by route. A truncated browser/movie run cannot
// look complete just because the group wrote a partial JSON file.
import { readFileSync,readdirSync,writeFileSync } from "node:fs";
import { join,resolve } from "node:path";
const out=resolve(process.argv[2]);
const read=p=>JSON.parse(readFileSync(p));
const timing=read(join(out,"timing-final/public-openings.json"));
const fitted=read(join(out,"base/models/mill-grey.tracks.json"));
if(fitted.sha256!==timing.model || fitted.tracks.length!==12)throw Error("Unexpected timing model or route count");
function groupRows(subdir,file){
  const rows=[];
  for(const g of readdirSync(join(out,subdir),{withFileTypes:true}).filter(g=>g.isDirectory())){
    const path=join(subdir,g.name),report=read(join(out,path,file));
    if(report.errors?.length)throw Error("Browser errors in "+path);
    for(const r of report.rows)rows.push({...r,path});
  }
  return rows;
}
const colours=groupRows("colour-final","report.json"),movies=groupRows("stream","stream.json");
const expected=fitted.tracks.map(t=>t.id).sort().join(",");
for(const rs of [timing.rows,colours,movies])if(rs.map(r=>r.id).sort().join(",")!==expected)throw Error("Missing or duplicated route in final evidence");
const lines=["# Complete opening on the phone profile","","3 Mbit/s at 60 ms RTT. Each timing opens a fresh WebKit context. The colour columns give mean |ΔL*| / p95 ΔE00 after the six-device-pixel blur.","",
  "| Route | Reveal s | Encoded B | Worst block | Worst named region | Max 30 fps block luma | End p99 (max / A–A max) | Result |",
  "|---|---:|---:|---|---|---:|---:|---|"];
const value=r=>Object.values(r).map(x=>x.name+" "+x.value.toFixed(2)).join(" / ");
for(const t of timing.rows){
  const c=colours.find(r=>r.id===t.id), m=movies.find(r=>r.id===t.id), a=c.appearance;
  if(!a || !Number.isFinite(m.maxBlockLumaFraction) || !Number.isFinite(t.ms) || !Number.isFinite(t.bytes))throw Error("Incomplete metrics for "+t.id);
  const p99=c.native.endVsCanonical.p99;
  const ok=t.pass && t.ms<5000 && c.model===timing.model && c.poseError<=1e-4 && a.passed && p99<=3 && c.withinRepeat && m.passed;
  const miss=Math.max(0,t.ms/1000-5);
  const route=`[${t.id}](${c.path}/${t.id}/first.png) · [final](${c.path}/${t.id}/final.png) · [stream](${m.path}/${m.video})`;
  lines.push(`| ${route} | ${(t.ms/1000).toFixed(3)} | ${t.bytes} | ${value(a.worstBlock)} | ${value(a.worstRegion)} | ${(m.maxBlockLumaFraction*100).toFixed(3)}% | ${p99} (${c.native.endVsCanonical.max} / ${c.native.canonicalRepeat.max}) | ${ok?"pass":"fail"}${miss?" (+"+miss.toFixed(3)+" s)":""} |`);
  if(!ok)process.exitCode=1;
}
writeFileSync(join(out,"release-report.md"),lines.join("\n")+"\n");
