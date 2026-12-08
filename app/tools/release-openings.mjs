import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
const dist=resolve(process.argv[2]);
if(!JSON.parse(readFileSync(join(dist,"models/index.json"))).models.includes("mill-grey.glb")){
  console.log("Stand-in build: no fitted model to package.");
  process.exit(0);
}
const work=mkdtempSync(join(tmpdir(),"windmill-openings-"));
const run=(script,...args)=>execFileSync(process.execPath,[fileURLToPath(new URL(script,import.meta.url)),...args],{stdio:"inherit"});
try {
  run("./opening-recipes.mjs",dist,join(work,"recipes"));
  run("./build-openings.mjs",dist,join(work,"recipes"),join(work,"packets"),join(work,"work"));
  run("./install-openings.mjs",dist,join(work,"packets"));
} finally { rmSync(work,{recursive:true,force:true}); }
