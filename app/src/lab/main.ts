import "./style.css";
import { MillClient } from "../bridge/client.ts";
import type { Command, Frame, WeatherInput } from "../bridge/protocol.ts";
import type { Cloth } from "../sim/sails.ts";
import type { SailNumber } from "../sim/stage.ts";
import { Readings, cumulativePercent, signals } from "./readings.ts";
import { plotSizes, plotTrace } from "./plot.ts";

const el = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const select = (id: string) => el<HTMLSelectElement>(id);
const input = (id: string) => el<HTMLInputElement>(id);
const button = (id: string) => el<HTMLButtonElement>(id);
const definitions = {
  rpm: ["Sail speed", "rpm", "#56b4e9"], wind: ["Axle wind", "m/s", "#0072b2"],
  tsr: ["Tip-speed ratio", "λ", "#009e73"], power: ["Windshaft power", "kW", "#d55e00"],
  output: ["Fine output", "kg/h", "#0072b2"],
};
const history = new Readings();
for (const key of signals) {
  const [label, unit] = definitions[key], card = document.createElement("article");
  card.className = "metric";
  card.innerHTML = `<h3>${label}</h3><strong class="value" id="value-${key}">—</strong><span class="metric-unit">${unit}</span><canvas id="plot-${key}" role="img" aria-label="${label} in ${unit} over the last 60 seconds"></canvas><div class="axis"><span>−60 s</span><span>Now</span></div>`;
  el("charts").append(card);
}
const settings: Cloth[] = ["vol", "duikertje", "lange halve", "halve", "hoge lijn", "stormeindje", "bare"];
for (let n = 1; n <= 4; n++) {
  const label = document.createElement("label"); label.htmlFor = "cloth-" + n; label.textContent = "Sail " + n;
  const field = document.createElement("select"); field.id = label.htmlFor;
  for (const setting of settings) field.add(new Option(setting, setting));
  field.onchange = () => void send({ type: "cloth", sail: n as SailNumber, setting: field.value as Cloth });
  label.append(field); el("cloth").append(label);
}

let view = "", frame: Frame | undefined, requestedSource: WeatherInput["mode"] = "live", weatherSerial = 0;
const client = new MillClient({ mode: "miller", displayHz: 30, mill: { initialRpm: 6, brakeRope: 1, engaged: { n: true, s: false } } });
const clock = new Intl.DateTimeFormat("en-GB", { timeZone: "Europe/Amsterdam", hour: "2-digit", minute: "2-digit", second: "2-digit" });
const notice = (message: string) => { el("notice").textContent = message; };
client.onerror = error => notice(error.message);
let lastDraw = -Infinity;
client.onFrame(f => {
  frame = f;
  history.append(f);
  if (f.paused || performance.now() - lastDraw >= 200) { render(); lastDraw = performance.now(); }
});
async function send(command: Exclude<Command, { type: "init" }>, success = "") {
  try {
    const result = await client.send(command);
    if (!result.accepted) {
      notice(result.reason === "too-strong" ? "Wind is too strong to index. Reef the accessible sail first." :
        "The mill cannot make that move in its current position.");
      render(); return;
    }
    notice(result.product ? `Collected ${result.product.productKg.toFixed(3)} kg at 75 µm.` : success);
    render();
  } catch (error) { notice(error instanceof Error ? error.message : String(error)); }
}

function navigate() {
  const id = location.hash.slice(1);
  view = ["controls", "material"].includes(id) ? id : "readings";
  for (const section of document.querySelectorAll("main > section")) (section as HTMLElement).hidden = section.id !== view;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.getAttribute("href") === "#" + view) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  }
  notice(""); render(); window.scrollTo(0, 0);
}
window.addEventListener("hashchange", navigate);
window.addEventListener("resize", () => render());
window.addEventListener("pagehide", event => { if (!event.persisted) client.close(); });
function liveSliders() { return { speed10: +input("speed").value, fromDeg: +input("bearing").value }; }
function sliderLabels() {
  el("speed-out").textContent = liveSliders().speed10.toFixed(1) + " m/s"; el("bearing-out").textContent = liveSliders().fromDeg + "°";
  el("heading-out").textContent = input("heading").value + "°";
}
async function weather(mode = select("weather").value as WeatherInput["mode"]) {
  requestedSource = mode; const version = ++weatherSerial;
  const result = await client.send({ type: "weather", weather: { mode, manual: liveSliders() } });
  if (version === weatherSerial && result.accepted) { notice(""); render(); }
}
const chooseWeather = () => { void weather().catch(error => notice(String(error))); };
select("weather").onchange = chooseWeather;
for (const id of ["speed", "bearing"]) {
  input(id).oninput = sliderLabels;
  input(id).onchange = () => { select("weather").value = "manual"; chooseWeather(); };
}
input("heading").oninput = sliderLabels;
input("heading").onchange = () => void send({ type: "controls", controls: { headingDeg: +input("heading").value } });
button("pause").onclick = () => void send({ type: frame?.paused ? "resume" : "pause" });
button("brake").onclick = () => void send({ type: "controls", controls: { brakeRope: frame?.mill.brake.lift ? 0 : 1 } });
button("next-sail").onclick = () => void send({ type: frame?.mill.stage.indexing ? "cancel-sail" : "next-sail" });
let requestedPairs: { n: boolean; s: boolean } | undefined;
let requestedChopping: boolean | undefined;
for (const id of ["north", "south"]) input(id).onchange = () => {
  requestedPairs = { n: input("north").checked, s: input("south").checked };
  void send({ type: "controls", controls: { engaged: requestedPairs } });
};
input("chop").onchange = () => {
  requestedChopping = input("chop").checked;
  void send({ type: "controls", controls: { chopping: requestedChopping } });
};
button("feed").onclick = () => {
  const kg = input("mass").valueAsNumber;
  if (!(kg > 0 && kg <= 100)) { notice("Enter a shovel mass above zero and up to 100 kg."); return; }
  const target = select("feed-target").value as "n" | "s" | "tub";
  if (target !== "tub") select("bed").value = target;
  void send({ type: "feed", target, kg }, `Added ${kg} kg.`);
};
button("sieve").onclick = () => void send({ type: "clear", pair: select("bed").value as "n" | "s", meshM: 75e-6 });
select("feed-target").onchange = () => { notice(""); render(); };
select("bed").onchange = () => { notice(""); render(); };

const compass = (yaw: number) => ((Math.round(90 - yaw * 180 / Math.PI) % 360) + 360) % 360;

function render() {
  if (!frame) return;
  const { mill, weather: w } = frame;
  const sourceNames = { live: "Live Zaandam", manual: "Manual wind", "replay-2026-11-30": "30 Nov 2026 · replay" };
  el("source").textContent = sourceNames[w.mode];
  const t = Math.floor(mill.timeS);
  el("clock").textContent = w.originUnix === null ? `${Math.floor(t/60)}:${String(t%60).padStart(2,"0")}` :
    clock.format((w.originUnix + t) * 1000) + " · NL";
  button("pause").disabled = false; button("pause").textContent = frame.paused ? "Resume" : "Pause";
  if (view === "readings") {
    const p = history.points.at(-1);
    if (p) for (const key of signals) {
      el("value-" + key).textContent = p[key].toFixed(key === "tsr" ? 2 : 1);
      plotTrace(el<HTMLCanvasElement>("plot-" + key), history.points, key, definitions[key][2]);
    }
  } else if (view === "controls") {
    el("sliders").hidden = requestedSource !== "manual" && w.mode !== "manual";
    el("weather-detail").textContent = w.mode === "replay-2026-11-30" ? (w.provisional ? "Provisional model wind · 11:00–13:00 CET" : w.source) :
      w.mode === "live" ? "Open-Meteo · current and hourly wind at De Kat" : requestedSource === "live" ? "Using the manual sliders." : "Reference wind at 10 m above ground.";
    const heading = compass(mill.angles.cap);
    el("actual-heading").textContent = `Cap faces ${Math.round(heading)}° · wind from ${Math.round(mill.hubWind.fromDeg)}°`;
    button("brake").textContent = mill.brake.lift > 0 ? "Apply brake" : "Release brake";
    const ready = mill.rpm === 0 && mill.brake.lift === 0 && !mill.stage.indexing;
    const bottom = mill.stage.bottomSail;
    for (let n = 1; n <= 4; n++) { const field = select("cloth-" + n); field.value = mill.cloth[n-1]; field.disabled = !ready || n !== bottom; }
    el("access").textContent = mill.stage.indexing ? `Bringing sail ${mill.stage.targetSail} down.` :
      ready && bottom ? `Sail ${bottom} is braked at the stage.` : "Set cloth when a braked sail is at the stage.";
    button("next-sail").textContent = mill.stage.indexing ? "Cancel sail move" : "Bring next sail down";
    button("next-sail").disabled = !ready && !mill.stage.indexing;
    const { engaged, chopping } = frame.machinery;
    if (requestedPairs?.n === engaged.n && requestedPairs.s === engaged.s) requestedPairs = undefined;
    if (requestedChopping === chopping) requestedChopping = undefined;
    input("north").checked = (requestedPairs ?? engaged).n; input("south").checked = (requestedPairs ?? engaged).s;
    input("chop").checked = requestedChopping ?? chopping;
  } else {
    const part = select("bed").value as "n" | "s", bed = frame.beds[part], target = select("feed-target").value;
    el("charge").textContent = target === "tub" ? `${frame.tub.tubKg.toFixed(2)} kg in tub · ${frame.tub.chipKg.toFixed(2)} kg chips` :
      `${frame.beds[target as "n" | "s"].bedKg.toFixed(2)} kg on bed`;
    el("sample-name").textContent = part === "n" ? "Champagne chalk" : "Red ochre";
    const hex = bed.colour ? "#" + bed.colour.map(c => c.toString(16).padStart(2,"0")).join("").toUpperCase() : "";
    el("swatch").style.background = hex || "transparent"; el("colour").textContent = hex ? "Dry blend · " + hex : "Empty bed";
    plotSizes(el<HTMLCanvasElement>("sizes"), cumulativePercent(bed.bins));
    el("passing").textContent = `${bed.passingKg.toFixed(3)} kg passes 75 µm · ${bed.baggedKg.toFixed(3)} kg collected`;
  }
}
sliderLabels(); navigate();
client.ready.then(f => {
  input("heading").value = String(compass(f.mill.angles.cap)); sliderLabels();
}).catch(error => notice("Could not start the mill. " + error.message));
