// node tools/fit-grind.ts [--write] [--target 80]
// The grind model's susceptibilities (grind/materials.ts fMat), refitted to the operator's "roughly 80 kg per hour" in the
// Bft 5 throughput lab (grind/lab.ts throughputTrial; GRIND.md): chalk's own on the open pair, and the one shared by the
// four Red Room earths (their group's 80 kilos an hour, as the mean of the four); the other materials are fractions of the
// earths' and follow it. Release 13: refitted after the open pair's working drag was refitted with the session's worked
// charge (tools/fit-chalk.ts; chalk-fit.json 118500 -> 74400), which turns the Bft 5 train faster. --write updates the two
// constants in grind/materials.ts. CPU only.
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { throughputTrial } from "../src/sim/grind/lab.ts";
import { materials } from "../src/sim/grind/materials.ts";
import type { MaterialId } from "../src/sim/grind/materials.ts";

const args = process.argv.slice(2);
const target = Number(args.includes("--target") ? args[args.indexOf("--target") + 1] : "80"), write = args.includes("--write");
const earths = ["yellow-ochre", "red-ochre", "raw-umber", "burnt-sienna"] as const satisfies readonly MaterialId[];
const set = (ids: readonly MaterialId[], f: number) => { for (const id of ids) (materials[id] as { fMat: number }).fMat = f; };
const kgh = (ids: readonly MaterialId[]) => ids.map((id) => throughputTrial(id).productKgh);
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;

function fitOne(ids: readonly MaterialId[], lo: number, hi: number) {
  const old = materials[ids[0]].fMat;
  while (hi - lo > 0.0005) {
    const mid = (lo + hi) / 2;
    set(ids, mid);
    const m = mean(kgh(ids));
    console.log(`  ${ids.length > 1 ? "earths" : ids[0]} fMat ${mid.toFixed(4)}: ${m.toFixed(2)} kg/h`);
    if (m > target) hi = mid; else lo = mid;
  }
  const f = Math.round(((lo + hi) / 2) * 1000) / 1000;
  set(ids, f);
  const each = kgh(ids);
  console.log(`${ids.length > 1 ? "earths (shared)" : ids[0]}: fMat ${old} -> ${f}: ${each.map((v, i) => `${ids[i]} ${v.toFixed(2)}`).join(", ")} kg/h`);
  return f;
}
const chalk = fitOne(["chalk"], 0.02, 1.5);
const earth = fitOne(earths, 0.02, 1.5);
if (write) {
  const p = fileURLToPath(new URL("../src/sim/grind/materials.ts", import.meta.url));
  let s = readFileSync(p, "utf8");
  const a = s.replace(/const earthSusceptibility = [\d.]+;/, `const earthSusceptibility = ${String(earth).replace(/^0\./, ".")};`);
  const b = a.replace(/(feedSizeM: \.018, fMat: )[\d.]+(,)/, `$1${String(chalk).replace(/^0\./, ".")}$2`);
  if (a === s || b === a) { console.error("materials.ts: the constants weren't where expected"); process.exit(1); }
  writeFileSync(p, b);
  console.log(`wrote ${p}`);
}
