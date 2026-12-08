// From project root: node app/src/sim/grind/report.ts local/simlab/grind
import { mkdir, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { batchTrial, throughputTrial, openPair } from "./lab.ts";
import { diametersM, massKg, passingKg } from "./distribution.ts";
import { materials } from "./materials.ts";
import type { MaterialId } from "./materials.ts";

const palette = ["#000000", "#0072B2", "#D55E00", "#009E73"]; // Okabe–Ito
const dashes = ["2 3", "8 3", "8 3 2 3", "none"];
const fmt = (x: number) => Number(x.toFixed(2)).toString();
const svgText = (x: number, y: number, label: string, attrs = "") =>
  `<text x="${x}" y="${y}" ${attrs}>${label}</text>`;

function plot(trial: ReturnType<typeof batchTrial>) {
  const { material, t90S, samples } = trial;
  const rpm = trial.meanSpindleRadS * 60 / (2 * Math.PI);
  const left = 68, right = 694, graphHeight = 142;
  const title = materials[material].label;
  const parts = [`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 556" width="740" height="556" role="img" aria-labelledby="title desc">
<title id="title">${title} grinding trial</title><desc id="desc">Cumulative particle size distributions during a 12 kg batch and the fractions passing three sieves over time.</desc>
<rect width="740" height="556" fill="white"/><g fill="#202529" font-family="system-ui, sans-serif" font-size="12">`,
    svgText(26, 32, title, 'font-size="23" font-weight="650"'),
    svgText(26, 56, `12 kg on the ${trial.pair === openPair ? "open pair" : "Red Room pair"} · ${fmt(rpm)} spindle rpm · 90% through 75 µm after ${fmt(t90S / 60)} min`)];
  const x = (fraction: number) => left + fraction * (right - left);
  function frame(top: number, title: string, ticks: [number, string][], xLabel: string) {
    parts.push(svgText(26, top - 31, title, 'font-size="15" font-weight="600"'));
    for (let i = 0; i <= 4; i++) {
      const lineY = top + graphHeight * (1 - i / 4);
      parts.push(`<path d="M${left} ${lineY}H${right}" stroke="#d1d6d9"/>`,
        svgText(left - 8, lineY + 4, `${25 * i}%`, 'text-anchor="end"'));
    }
    for (const [f, label] of ticks) parts.push(svgText(x(f), top + graphHeight + 16, label, 'text-anchor="middle"'));
    parts.push(svgText((left + right) / 2, top + graphHeight + 36, xLabel, 'text-anchor="middle"'));
  }
  function series(points: number[][], colourIndex: number, legendX: number, legendY: number, label: string) {
    const style = `fill="none" stroke="${palette[colourIndex]}" stroke-width="2.3" stroke-dasharray="${dashes[colourIndex]}"`;
    parts.push(`<polyline ${style} points="${points.map(([px, py]) => fmt(px) + "," + fmt(py)).join(" ")}"/>`,
      `<path d="M${legendX} ${legendY}h24" ${style}/>`, svgText(legendX + 29, legendY + 4, label));
  }
  const top = 119, lower = 365;
  frame(top, "Cumulative mass passing by grain diameter", [[0,"2"],[.25,"20"],[.5,"200"],[.75,"2,000"],[1,"20,000"]],
    "Representative sieve diameter (µm, logarithmic)");
  for (const [i, frac] of [0, .25, .5, 1].entries()) {
    const sample = samples[Math.round(frac * (samples.length - 1))];
    let cumulative = 0;
    const kg = massKg(sample.bins);
    const points = diametersM.map((_, k) => {
      cumulative += sample.bins[k];
      return [x(k / (diametersM.length - 1)), top + graphHeight * (1 - cumulative / kg)];
    });
    series(points, i, left + i * 150, top - 12, fmt(sample.seconds / 60) + " min");
  }
  frame(lower, "Mass passing the chosen sieves over time", [0,.25,.5,.75,1].map(f => [f, fmt(f * t90S / 60)]),
    "Grinding time (min)");
  for (const [i, mesh] of [25, 75, 250].entries()) {
    const points = samples.map(s => [x(s.seconds / t90S),
      lower + graphHeight * (1 - passingKg(s.bins, mesh * 1e-6) / massKg(s.bins))]);
    series(points, i + 1, left + i * 150, lower - 12, mesh + " µm");
  }
  return parts.join("\n") + "\n</g></svg>\n";
}

async function report(directory: string) {
  const calibration = throughputTrial("chalk");
  await mkdir(directory, { recursive: true });
  const columns = ["minute", "measured", "productKg", "retainedKg", "travelRad", "windJ", "grindingJ", "bedJ"] as const;
  const minutes = calibration.minutes.map(m => columns.map(c => m[c]).join(","));
  await writeFile(join(directory, "chalk-bft5.csv"), [columns.join(","), ...minutes, ""].join("\n"));
  const summary = ["material,pair,kg_h,t90_s,relative_to_chalk,mean_batch_spindle_rpm,batch_work_kJ_per_kg,coarse_hex,fine_hex"];
  const chalk = batchTrial("chalk");
  for (const material of Object.keys(materials) as MaterialId[]) {
    const trial = material === "chalk" ? chalk : batchTrial(material);
    const rate = material === "chalk" ? calibration : throughputTrial(material);
    const kg = massKg(trial.samples[0].bins);
    const stops = materials[material].colour;
    const hex = (rgb: readonly number[]) => "#" + rgb.map(v => v.toString(16).padStart(2, "0")).join("");
    summary.push([material, trial.pair, fmt(rate.productKgh), trial.t90S, fmt(trial.t90S / chalk.t90S),
      fmt(trial.meanSpindleRadS * 60 / (2 * Math.PI)), fmt(trial.joules / kg / 1000),
      hex(stops[0]), hex(stops[2])].join(","));
    const header = ["seconds", ...diametersM.map(d => `kg_at_${Number((d * 1e6).toPrecision(6))}um`)];
    const csv = [header.join(","), ...trial.samples.map(s => [s.seconds, ...s.bins].join(",")), ""].join("\n");
    await Promise.all([writeFile(join(directory, material + ".csv"), csv),
      writeFile(join(directory, material + ".svg"), plot(trial))]);
  }
  await writeFile(join(directory, "materials.csv"), summary.join("\n") + "\n");
  const { bed, minutes: _minutes, ...values } = calibration;
  const results = { openPair, ...values, bedKg: bed.bedKg, baggedKg: bed.baggedKg, fedKg: bed.fedKg };
  await writeFile(join(directory, "chalk-bft5.json"), JSON.stringify(results, null, 2) + "\n");
  console.log(JSON.stringify(results, null, 2));
  console.log(summary.join("\n"));
}

if (import.meta.main) {
  if (process.argv.length !== 3) throw new Error("Usage: node app/src/sim/grind/report.ts OUTPUT_DIRECTORY");
  await report(resolve(process.argv[2]));
}
