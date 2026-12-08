// De Kat, working: the app. Loads the mill (the GLB if the asset step copied one in, else the stand-in), runs the drive
// at the true ratios, and puts the camera on the designated tracks.

import { LinearMipmapLinearFilter, Box3, DoubleSide, FloatType, Frustum, Matrix4, Mesh, MeshBasicMaterial, Quaternion, Raycaster, SphereGeometry, Vector2, Vector3, WebGLRenderTarget } from "three";
import type { PerspectiveCamera } from "three";
import type { Object3D, Texture } from "three";
import driveSpec from "../../spec/drive.json";
import type { DriveSpec } from "./drive/drive.ts";
import { camLift as camLiftOf, headingToYaw, wrapPi, yawToHeading } from "./drive/drive.ts";
import { START_HEADING_DEG, START_RPM } from "./config.ts";
import { loadMill, runnerRooms } from "./model/mill.ts";
import { LoadError, fetchJson, mb } from "./model/fetch.ts";
import { makeProbe } from "./model/probe.ts";
import { Swings } from "./model/swings.ts";
import { Exploder } from "./render/explode.ts";
import { ExplodeCamera, makeExplodeMode } from "./tour/explode-camera.ts";
import { ExplodeDock, explodeWords } from "./ui/explode-dock.ts";
import { SimView } from "./simview/index.ts";
import { filmedOffsetS, replayStartUnix } from "./sim/weather.ts";
import startWind from "./sim/data/start-wind.json" with { type: "json" };
import type { WeatherInput } from "./bridge/protocol.ts";
import { filmedLabel, whyStill } from "./ui/why.ts";
import type { WindChoice } from "./ui/why.ts";
import { PHASES, phasedClearance, phasedRoom } from "./model/phased.ts";
import { Rig } from "./model/rig.ts";
import { createView } from "./render/scene.ts";
import { MaterialLibrary, libraryBakeTint, libraryDebug, libraryDetail, libraryHaze, libraryMipBias, libraryMirror, libraryOutdoorGain, libraryShore, libraryWind, WITHOUT_NORMALS } from "./render/library.ts";
import { Mirror, REFLECT_LAYER } from "./render/mirror.ts";
import type { Tier } from "./render/library.ts";
import { StreamPlanner, firstViewSlots, streamOrder } from "./render/stream-plan.ts";
import { LoadProgress, megabytes } from "./ui/loading.ts";
import { anchorOf, batchMeshes, undrawnParts } from "./render/batch.ts";
import { BakedLighting } from "./render/baked.ts";
import { Adaptation, EYE_TAU, ease, legacyRooms, roomsFrom } from "./render/eye.ts";
import { SKY_STOPS, Sky, FILMED_MIRROR_LIFT, FILMED_SKY_LIGHT } from "./render/sky.ts";
import { loadCity, reachHorizon } from "./render/city.ts";
import { SkyControl, clockText, initialSky, isWeather, parseClock, presetMinutes } from "./render/sky-control.ts";
import type { PresetTime, SkyState } from "./render/sky-control.ts";
import { SKY_CHOICES } from "./render/look.ts";
import type { SkyChoice, SkyWeather } from "./render/look.ts";
import type { City } from "./render/city.ts";
import { whiteBalance } from "./render/white-balance.ts";
import { SailCloth, inCloth } from "./render/cloth.ts";
import { fullCloth } from "./sim/sails.ts";
import type { Cloth } from "./sim/sails.ts";
import { RunnerDustCloud } from "./render/dust.ts";
import { BedCharges } from "./render/charge.ts";
import { TubCharge } from "./render/tub.ts";
import type { ChipBurst } from "./simview/worker-visuals.ts";
import { courseLod } from "./render/reed-courses.ts";
import { modelThatch } from "./render/thatch.ts";
import { LightShafts, enclosed } from "./render/shafts.ts";
import { MillSound } from "./ui/sound.ts";
import { FeedPanel } from "./ui/feed.ts";
import type { FeedStation } from "./sim/grind/feed.ts";
import type { Batches } from "./render/batch.ts";
import type { Eye } from "./render/stream-plan.ts";
import { applyLighting, shadowsOn } from "./render/environment.ts";
import { FreeCamera } from "./tour/free-camera.ts";
import { Input } from "./tour/input.ts";
import type { Scheme } from "./tour/input.ts";
import { TourCamera } from "./tour/tour-camera.ts";
import { CameraController, makeFreeMode, makeTourMode } from "./tour/camera-controller.ts";
import { OverviewCamera, makeOverviewMode } from "./tour/overview-camera.ts";
import { OverviewStage, overviewFitPoints, overviewTrackHex } from "./render/overview-stage.ts";
import type { OverviewShellMode } from "./render/overview-stage.ts";
import { gateFences, nodePoints } from "./tour/fence.ts";
import { GateController, gateIds, gateOpenDegOf, gatePlan, readGateZones } from "./model/gate.ts";
import { openSide } from "./content/pairs.ts";
import { SECTION_ORDER } from "./tour/types.ts";
import { Caption, Highlighter, PartCard, pickPart, sectionName, trackTitle } from "./ui/labels.ts";
import { partPitchNudgeRad, resolvePartTap, sheetViewOffsetPx } from "./ui/selection.ts";
import { parts } from "./content/parts.ts";
import type { Lang } from "./ui/labels.ts";
import type { Track } from "./tour/types.ts";
import { ownIndex } from "./model/bvh.ts";
import { VisibleSet, indexMeshes, interiorDrawables, shellOf, sigOf } from "./render/visible.ts";
import { mergeRules } from "./render/batch.ts";
import type { VisibleData } from "./render/visible.ts";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
/** Whether this build carries the mill's sound bank (vite.config.ts). */
declare const __MILL_AUDIO__: boolean;

const store = {
  get(k: string): string | null { try { return localStorage.getItem(`dekat.${k}`); } catch { return null; } },
  set(k: string, v: string): void { try { localStorage.setItem(`dekat.${k}`, v); } catch { /* private mode */ } },
};

async function main(): Promise<void> {
  const timing: Record<string, number> = {};
  const t0 = performance.now();
  const canvas = $<HTMLCanvasElement>("view");
  const view = createView(canvas);
  const loadLine = $("load-line"), loadFill = $("load-fill");
  // The loading screen holds until the first view is complete (release 8, design note of 1 Dec: a slow load is
  // fine, hidden behind the loading screen): the model; then the maps the opening track sees and every area's
  // light, by bytes; then a hidden pass that prepares every view (ui/loading.ts). Only then does it lift.
  const progress = new LoadProgress([{ id: "model", weight: 20 }, { id: "data", weight: 70 }, { id: "warm", weight: 10 }]);
  const showProgress = (line: string, v: number) => { loadLine.textContent = line; loadFill.style.width = `${(v * 100).toFixed(1)}%`; };
  /** What waits for the screen to lift (the first-run hint, the first caption). */
  const revealHooks: (() => void)[] = [];
  const loading = {
    phase: "model" as "model" | "data" | "warm" | "ready", revealedAt: null as number | null, allReadyAt: null as number | null, warmMs: null as number | null, value: 0,
    atReveal: null as { track: string; ready: boolean; fading: number; programs: number } | null,
  };
  const mill = await loadMill({
    onProgress: (p) => {
      showProgress(`Loading the mill… ${mb(p.loaded)}${p.total ? ` of ${mb(p.total)}` : ""}${p.attempt > 1 ? ` (try ${p.attempt} of ${p.tries})` : ""}`,
        progress.set("model", p.total ? p.loaded : 0.6, p.total || 1));
    },
    onRetry: (e) => { loadLine.textContent = `${e.message}. Trying again…`; console.warn(e.message); },
  });
  timing.model = Math.round(performance.now() - t0);
  progress.set("model", 1);
  loading.phase = "data";
  view.scene.add(mill.root);
  // The shipped meshes in load order (before anything batches them): the visible set names drawables by them.
  indexMeshes(mill.root);
  // The mirror's interior rule (mirror.ts): the whole box; ?mirrorRule=centre for release 9's, its proof's A.
  Mirror.rule = new URLSearchParams(location.search).get("mirrorRule") === "centre" ? "centre" : "box";
  // The merge across an unread TEXCOORD_2 (batch.ts attrsRead): on; ?uv2merge=off keeps release 9's rule (its proof's A).
  mergeRules.strictUv2 = new URLSearchParams(location.search).get("uv2merge") === "off";
  // The visible set measured for these bytes (tools/visible-set.mjs), if the release carries one.
  let visibleSet: VisibleSet | null = null;
  if (mill.source === "glb" && mill.url && mill.sha256 && new URLSearchParams(location.search).get("visible") !== "off") {
    void fetch(mill.url.replace(/\.glb$/, ".visible.json")).then((r) => (r.ok ? r.json() as Promise<VisibleData> : null)).then((d) => {
      if (d && d.sha256 === mill.sha256) visibleSet = new VisibleSet(d);
      else if (d) report.push("visible set: made for another export of the model; everything drawn");
    }).catch(() => { /* none shipped: everything drawn */ });
  }
  const rig = new Rig(mill, driveSpec as unknown as DriveSpec);
  // The sails' cloth (contract "Sail cloth"): each sail shows the cloth:<setting> the simulation has set; full cloth
  // until it says otherwise (and in a check with the simulation off).
  const sailCloth = new SailCloth(mill.parts);
  sailCloth.apply(fullCloth);
  const report = [...mill.report, ...rig.report];
  if (report.length) console.info(`[mill] ${mill.source}:\n  ${report.join("\n  ")}`);

  // Ray tests against the solid model (fly-or-fade between tracks, hotspot visibility, free-camera floors).
  const probe = makeProbe(mill);
  const blocked = (a: Vector3, b: Vector3) => probe.blocked(a, b);

  timing.rig = Math.round(performance.now() - t0) - timing.model;
  const t1 = performance.now();
  // The asset step bakes the fitted tracks for each GLB; use them when they're for these exact bytes.
  let tracks: Track[] | null = null;
  if (mill.source === "glb" && mill.url && mill.sha256) {
    try {
      loadLine.textContent = "Loading the camera tracks…";
      const baked = await fetchJson<{ sha256: string; tracks: Track[] }>(mill.url.replace(/\.glb$/, ".tracks.json"));
      if (baked.sha256 === mill.sha256) { tracks = baked.tracks; timing.bakedTracks = 1; }
      else report.push("tracks: the bake is for another export of the model; fitted at load");
    } catch (e) {
      // Not fatal: the tracks can be fitted here, only slower.
      report.push(`tracks: ${e instanceof Error ? e.message : String(e)}; fitted at load`);
      loadLine.textContent = "Fitting the camera tracks…";
      await new Promise((r) => requestAnimationFrame(r));
    }
  }
  if (!tracks) {
    const { buildTracks } = await import("./tour/tracks.ts");
    tracks = buildTracks(mill, { room: phasedRoom(rig, probe, 4), sees: (e, a, r) => probe.sees(e, a, r), hit: (p, d, far) => probe.hit(p, d, far, true) });
  }
  timing.tracks = Math.round(performance.now() - t1);
  const trackList: Track[] = tracks; // fixed from here (the functions below can't narrow the let)
  const tour = new TourCamera(tracks, { cap: () => rig.capFrame() }, (a, b) => blocked(a, b));
  const free = new FreeCamera(probe);
  const capCentreY = mill.anchors.get("cap-centre")?.getWorldPosition(new Vector3()).y ?? 18.0;
  const overview = new OverviewCamera({ centre: new Vector3(0, capCentreY * 0.58, 0), aspect: () => view.camera.aspect });
  // The hero framing fits every track, the sail tips and the base at the phone's aspect (release 13).
  overview.setFitPoints(overviewFitPoints(mill, trackList));
  const camera = new CameraController(makeTourMode(tour), makeFreeMode(free, tour));
  camera.register(makeOverviewMode(overview));
  const overviewStage = new OverviewStage(view.scene, mill, trackList, {
    setUnbatched: (on) => {
      if (on) {
        baked?.enable(false);
        batches?.enable(false);
      } else if (!greyIn.checked) {
        baked?.enable(true);
        batches?.enable(true);
      }
    },
    setLocalClipping: (on) => {
      view.renderer.localClippingEnabled = on;
    },
  });
  let scheme: Scheme = (store.get("scheme") as Scheme) === "B" ? "B" : "A";
  let hotspotsOn = store.get("hotspots") !== "off";

  // Start where the URL says (?track=id), else the first track.
  const q = new URLSearchParams(location.search);
  const startId = q.get("track");
  if (startId && tracks.some((t) => t.id === startId)) tour.setTrack(startId, { instant: true });

  // The cap opens at the heading it was filmed at (config.ts), unless the URL says otherwise (?heading=deg).
  const heading = Number(q.get("heading") ?? START_HEADING_DEG);
  rig.drive.capYaw = rig.drive.targetCapYaw = rig.drive.capRestYaw + wrapPi(headingToYaw(heading) - rig.drive.capRestYaw);
  rig.apply();
  mill.root.updateMatrixWorld(true);
  rig.drive.setTargetRpm(Number(q.get("rpm") ?? START_RPM));
  rig.drive.sailRate = (rig.drive.targetRpm * Math.PI * 2) / 60; // already turning when the page opens

  // The real simulation (the simulation work's worker, through src/simview): the wind turns the sails, the virtual miller
  // tends the mill, and the brake rope and the stones' engagement move their levers. If its worker isn't ready within
  // 5 s (or ?sim=off, or ?rpm= asks for a fixed speed), the speed and heading sliders drive the mill as before.
  const swings = new Swings(mill);
  // The exploded view (explode.ts): `?explode=0.6` opens the page on it; window.__windmill.explode drives it.
  let tubRiders: { object: Object3D; group: string }[] | null = null;
  const exploder = new Exploder({
    root: mill.root, scene: view.scene, parts: mill.parts, movers: [...rig.movers(), ...swings.nodes()],
    // The tub's charge is drawn beside the mill, not in it: it leaves with the chopper.
    riders: () => (tubRiders ??= ["tub-pieces", "tub-chips-flying", "tub-chips"].map((n) => view.scene.getObjectByName(n))
      .filter((o): o is Object3D => !!o).map((object) => ({ object, group: "chopper" }))),
    // A part's glow lies over the closed mill, and a piece cut while its part glows would keep the glowing material.
    beforeOpen: () => highlighter.clear(),
  });
  exploder.set(Number(q.get("explode") ?? 0));
  const explodeCam = new ExplodeCamera({ amount: () => exploder.get(), windshaft: () => exploder.windshaft(), aspect: () => view.camera.aspect });
  camera.register(makeExplodeMode(explodeCam));
  // The stage's safety gates (release 7, gate.ts; contract "The stage gates"): each hinged, opened by the cap's yaw by
  // the rule over its own reach zones (derived from the model by the asset step), and the stage paths' fences follow
  // them (fence.ts). A gate without zones for these bytes stays closed (reported: the app check fails).
  const capYawDeg = () => ((rig.drive.capYaw - rig.drive.capRestYaw) * 180) / Math.PI;
  const gates = new Map<string, GateController>();
  const gateHere = gateIds(mill.parts).filter((id) => swings.has(id));
  if (gateHere.length) {
    try {
      const all = readGateZones(await fetchJson<unknown>(mill.url!.replace(/\.glb$/, ".gate.json")));
      for (const id of gateHere) {
        const z = all[id], node = mill.parts.get(id)!, plan = gatePlan(node, nodePoints(node));
        if (!z) { report.push(`gate ${id}: no reach zones; it stays closed`); continue; }
        if (mill.sha256 && z.model !== mill.sha256.slice(0, 16)) { report.push(`gate ${id}: its reach zones are for another export of the model; it stays closed`); continue; }
        if (!plan) { report.push(`gate ${id}: no plan (no meshes?); it stays closed`); continue; }
        const g = new GateController(plan, z, (f) => swings.set(id, f));
        g.settle(capYawDeg());
        gates.set(id, g);
      }
    } catch (e) { report.push(`gates: no reach zones (${e instanceof Error ? e.message : String(e)}); they stay closed`); }
  }
  const fencesNow = () => gateFences(mill.root, tracks, Object.fromEntries([...gates].map(([id, g]) => [id, { distance: g.distance, version: () => g.version, settled: g.settled }])));
  tour.setFences(fencesNow());
  // The first frame chooses a probe volume before it advances the tour camera. With the
  // preloaded metadata it can already see the bakes, so start that choice at the visitor's eye.
  tour.aspect = view.camera.aspect;
  tour.apply(view.camera);
  view.camera.updateMatrixWorld(true);
  // The runners' chalk dust (dust.ts): only with the simulation, which says how much each runner lifts.
  const dustCloud = mill.source === "glb" ? new RunnerDustCloud(mill.parts, matchMedia("(pointer: coarse)").matches ? 800 : 1500) : null;
  if (dustCloud) mill.root.add(dustCloud.points);
  let sim: SimView | null = null;
  let simWhy = "";
  // The wind (release 13, item 5): the live Zaandam wind, the morning it was filmed, or the visitor's own; ?weather= first,
  // then the choice the mill panel remembered.
  const winds = ["live", "filmed", "set"] as const;
  const num = (v: string | null, lo: number, hi: number, d: number) => { const x = Number(v); return v !== null && v !== "" && Number.isFinite(x) ? Math.min(hi, Math.max(lo, x)) : d; };
  let windChoice: WindChoice = winds.find((c) => c === q.get("weather")) ?? winds.find((c) => c === store.get("wind")) ?? "live";
  const ownWind = { speed10: num(q.get("speed") ?? store.get("wind-speed"), 0, 20, 5), fromDeg: num(q.get("from") ?? store.get("wind-from"), 0, 355, 225), steady: q.has("steady") };
  const weatherFor = (c: WindChoice, offsetS?: number): WeatherInput => c === "filmed" ? { mode: "replay-2026-11-30", replayOffsetS: offsetS ?? filmedOffsetS }
    : c === "set" ? { mode: "manual", manual: { speed10: ownWind.speed10, fromDeg: ownWind.fromDeg, ...(ownWind.steady ? { turbulence: 0, meanderDeg: 0, gusts: [] } : {}) } }
    : { mode: "live" };
  if (q.get("sim") !== "off" && !q.has("rpm")) {
    loadLine.textContent = "Starting the wind…";
    let opened: SimView | null = null;
    try {
      // The wind the visitor chose in the mill panel (store "wind"), or ?weather=: filmed is the morning it was filmed (30 Nov,
      // the replayed wind) from a time of that day (?time=11:47, the IMG_2036) or the replay's start; live the wind at
      // Zaandam; set their own (?speed= m/s at 10 m, ?from= degrees, ?steady for no turbulence or gusts).
      // With ?sky= naming a sky, ?time= and ?date= are the sun's (sky-control.ts) and the replay reads ?windtime=.
      const windTime = q.get("windtime") ?? (SKY_CHOICES.includes(q.get("sky") as SkyChoice) ? "12:20" : q.get("time"));
      const at = windTime ? Date.parse(`2026-11-30T${windTime}:00+01:00`) / 1000 - replayStartUnix : 0;
      opened = SimView.open(rig, { weather: weatherFor(windChoice, q.get("weather") === "filmed" ? Math.max(0, at) : undefined) });
      await Promise.race([opened.client.ready, new Promise((_, no) => setTimeout(() => no(new Error("its worker wasn't ready within 5 s")), 5000))]);
      sim = opened;
      sim.render();
    } catch (e) {
      opened?.close();
      simWhy = e instanceof Error ? e.message : String(e);
      report.push(`sim: ${simWhy}; the sliders drive the mill`);
    }
  } else simWhy = q.get("sim") === "off" ? "turned off (?sim=off)" : "a fixed speed was asked for (?rpm=)";

  // The charge on the beds (render/charge.ts), when the simulation runs.
  const charges = mill.source === "glb" && sim ? new BedCharges(mill.parts, view.scene) : null;
  const tubCharge = charges ? new TubCharge(mill.parts, view.scene, (p, dir, far) => probe.hit(p, dir, far)) : null;

  // Sound (ui/sound.ts): the simulation's own mix, from the first tap, gentle, with a mute on screen. ?sound=off for the
  // checks: they tap, and nothing may play while checking.
  const soundSim = q.get("sound") === "off" || !__MILL_AUDIO__ ? null : sim;
  if (!__MILL_AUDIO__) report.push("sound: this build has no sample bank (public/audio, tools/audio/prepare.py)");
  const sound = new MillSound({
    button: $<HTMLButtonElement>("sound-btn"),
    source: soundSim ? { latest: () => soundSim.client.poses.latest, onFrame: (l) => soundSim.client.onFrame(l) } : null,
    camera: view.camera,
    muted: store.get("sound") === "off",
    onMuted: (m) => store.set("sound", m ? "off" : "on"),
  });

  // ── Interface ──────────────────────────────────────────────────────────────────────────────────
  const listEl = $("list"), panelEl = $("panel"), listBody = $("list-body");
  const openSheet = (el: HTMLElement, open?: boolean) => {
    const show = open ?? el.hidden;
    for (const s of [listEl, panelEl]) s.hidden = true;
    el.hidden = !show;
    if (show && el === listEl) listBody.querySelector<HTMLElement>(".trk.on")?.scrollIntoView({ block: "nearest" });
  };
  for (const btn of document.querySelectorAll<HTMLElement>("#list [data-close], #panel [data-close]")) btn.addEventListener("click", () => openSheet(btn.closest(".sheet") as HTMLElement, false));
  $("track-btn").addEventListener("click", () => openSheet(listEl));
  $("settings-btn").addEventListener("click", () => openSheet(panelEl));
  $("mill-btn").addEventListener("click", () => openSheet(panelEl));
  $("prev").addEventListener("click", () => goStep(-1));
  $("next").addEventListener("click", () => goStep(1));

  // Track list, grouped by section (re-drawn when the language changes).
  let lang: Lang = store.get("lang") === "nl" ? "nl" : "en";
  const drawList = () => {
    listBody.innerHTML = "";
    // Top entry: Whole-mill 3D Overview
    const ovBtn = document.createElement("button");
    ovBtn.className = "trk trk-overview";
    ovBtn.dataset.overview = "1";
    ovBtn.innerHTML = `<b></b><span></span>`;
    ovBtn.querySelector("b")!.textContent = lang === "nl" ? "Overzicht · hele molen" : "Whole-mill 3D overview";
    ovBtn.querySelector("span")!.textContent = lang === "nl"
      ? "Draai om de transparante molen en tik op een camerabaan"
      : "Orbit the ghosted mill with every camera track glowing inside";
    ovBtn.classList.toggle("on", camera.mode === "overview");
    ovBtn.addEventListener("click", () => { openSheet(listEl, false); enterOverview(); });
    listBody.append(ovBtn);
    for (const sec of SECTION_ORDER) {
      const ts = tracks.filter((t) => t.section === sec);
      if (!ts.length) continue;
      const h = document.createElement("h3");
      h.textContent = sectionName(sec, lang);
      listBody.append(h);
      for (const t of ts) {
        const b = document.createElement("button");
        b.className = "trk";
        b.dataset.id = t.id;
        b.innerHTML = `<b><i class="trk-dot" style="background:${overviewTrackHex(t)}"></i><span></span></b><span class="trk-sub"></span>`;
        b.querySelector("b span")!.textContent = trackTitle(t, lang);
        b.querySelector(".trk-sub")!.textContent = lang === "en" ? t.blurb ?? "" : t.label;
        b.classList.toggle("on", camera.mode !== "overview" && t.id === tour.track.id);
        b.addEventListener("click", () => { go(t.id); if (matchMedia("(max-width: 600px)").matches) openSheet(listEl, false); });
        listBody.append(b);
      }
    }
  };
  drawList();

  // Settings. With the simulation running, the wind and the virtual miller run the mill (its own controls come with
  // miller mode); the sliders are the fallback.
  $("mill-manual").hidden = !!sim;
  const simNote = $("sim-note");
  simNote.hidden = false;
  simNote.textContent = `The simulation isn't running (${simWhy}), so the sliders below drive the mill.`;
  const msText = (v: number) => `${lang === "nl" ? v.toFixed(1).replace(".", ",") : v.toFixed(1)} m/s`;
  const compassL = (d: number) => (lang === "nl" ? ["N", "NO", "O", "ZO", "Z", "ZW", "W", "NW"] : ["N", "NE", "E", "SE", "S", "SW", "W", "NW"])[Math.round(d / 45) % 8];
  const windOut = $("wind-out");
  // What turns the sails, from the simulation's own frame: the live Zaandam wind (or its fallback if that couldn't be
  // fetched), the filmed morning, or the visitor's own.
  const describeWind = () => {
    const w = sim?.client.poses.latest?.weather;
    if (!w) return;
    const r = w.reference, nl = lang === "nl";
    const now = `${msText(r.speed10)} · ${compassL(r.fromDeg)}`;
    if (windOut.textContent !== now) windOut.textContent = now;
    const at = nl ? `nu ${msText(r.speed10)} uit het ${compassL(r.fromDeg)}` : `now ${msText(r.speed10)} from ${compassL(r.fromDeg)}`;
    const miller = nl ? "Een virtuele molenaar kruit de kap en zet de zeilen en de vang." : "A virtual miller sets the cap, the cloth and the brake.";
    const text = (w.mode === "live" ? (nl ? `De wind drijft de molen: de wind van nu bij Zaandam (${w.source}), ${at}. ` : `The wind runs the mill: the live wind at Zaandam (${w.source}), ${at}. `)
      : w.mode === "replay-2026-11-30" ? (nl ? `De wind drijft de molen: de ochtend van de opnames, 30 nov (${w.source}), ${at}. ` : `The wind runs the mill: the morning it was filmed, 30 Nov (${w.source}), ${at}. `)
      : windChoice === "set" ? (nl ? `De wind drijft de molen: je eigen wind, ${at}. ` : `The wind runs the mill: your own wind, ${at}. `)
      : (nl ? `De wind van nu kon niet worden opgehaald, dus een vaste wind (${at}) drijft de molen. ` : `The live wind couldn't be fetched, so a steady wind (${at}) runs the mill. `)) + miller;
    if (simNote.textContent !== text) simNote.textContent = text;
  };
  // Why the sails are still (ui/why.ts): after 3 s at 0 rpm, beside the rpm chip; N measured by tools/start-wind.ts.
  const whyEl = $("why"), whyText = $("why-text"), whyBtn = $<HTMLButtonElement>("why-btn"), timeBadge = $("time-badge");
  let stillSince = -1;
  const updateWhy = () => {
    const f = sim?.client.poses.latest;
    if (!f || camera.mode === "overview" || exploder.active || !timeBadge.hidden || Math.abs(f.mill.rpm) >= 0.05) { stillSince = -1; whyEl.hidden = true; return; }
    const now = performance.now();
    if (stillSince < 0) stillSince = now;
    if (now - stillSince < 3000) return;
    const w = whyStill(f, windChoice, lang, startWind.startsAboveMs);
    if (!w) { whyEl.hidden = true; return; }
    if (whyText.textContent !== w.text) whyText.textContent = w.text;
    whyEl.dataset.reason = w.reason;
    whyBtn.hidden = !w.offerFilmed;
    whyBtn.textContent = filmedLabel(lang);
    whyEl.hidden = false;
  };
  // The wind choice in the mill panel: switches the running simulation's weather (the bridge's weather command, no
  // reload) and is remembered for the next visit.
  const windGroup = $("wind-group"), windSet = $("wind-set");
  const windSpeedIn = $<HTMLInputElement>("wind-speed-in"), windFromIn = $<HTMLInputElement>("wind-from-in");
  windGroup.hidden = !sim;
  windSpeedIn.value = String(ownWind.speed10);
  windFromIn.value = String(ownWind.fromDeg);
  const showWindChoice = () => {
    for (const b of document.querySelectorAll<HTMLElement>("[data-wind]")) b.setAttribute("aria-checked", String(b.dataset.wind === windChoice));
    windSet.hidden = windChoice !== "set";
    $("wind-speed-out").textContent = msText(ownWind.speed10);
    $("wind-from-out").textContent = `${compassL(ownWind.fromDeg)} ${ownWind.fromDeg}°`;
  };
  const relabelWind = () => {
    const nl = lang === "nl";
    $("wind-label").textContent = "Wind";
    const names: Record<WindChoice, string> = nl ? { live: "Live", filmed: "Gefilmd", set: "Zelf" } : { live: "Live", filmed: "Filmed, 30 Nov", set: "Your own" };
    for (const b of document.querySelectorAll<HTMLElement>("[data-wind]")) b.textContent = names[b.dataset.wind as WindChoice];
    $("wind-speed-label").textContent = nl ? "Snelheid op 10 m" : "Speed at 10 m";
    $("wind-from-label").textContent = nl ? "Uit" : "From";
    whyBtn.textContent = filmedLabel(lang);
    showWindChoice();
    describeWind();
    if (!whyEl.hidden) updateWhy();
  };
  const setWind = (c: WindChoice) => {
    windChoice = c;
    store.set("wind", c);
    showWindChoice();
    whyEl.hidden = true;
    stillSince = -1;
    if (sim) void sim.client.send({ type: "weather", weather: weatherFor(c) }).then(() => describeWind(), (e: unknown) => report.push(`wind: ${String(e)}`));
  };
  for (const b of document.querySelectorAll<HTMLElement>("[data-wind]")) b.addEventListener("click", () => setWind(b.dataset.wind as WindChoice));
  windSpeedIn.addEventListener("input", () => { ownWind.speed10 = Number(windSpeedIn.value); showWindChoice(); });
  windFromIn.addEventListener("input", () => { ownWind.fromDeg = Number(windFromIn.value); showWindChoice(); });
  const keepOwn = () => {
    store.set("wind-speed", String(ownWind.speed10));
    store.set("wind-from", String(ownWind.fromDeg));
    if (windChoice === "set") setWind("set");
  };
  windSpeedIn.addEventListener("change", keepOwn);
  windFromIn.addEventListener("change", keepOwn);
  whyBtn.addEventListener("click", () => setWind("filmed"));
  showWindChoice();
  // The sky (release 14, render/sky-control.ts): the look alone, "filmed" unless the page or the visitor says otherwise.
  // The wind above stays its own choice.
  let skies: SkyControl | null = null;
  const timeIn = $<HTMLInputElement>("time-in");
  const showSky = () => {
    for (const b of document.querySelectorAll<HTMLElement>("[data-sky]")) b.setAttribute("aria-checked", String(b.dataset.sky === skies?.state.sky));
    const c = skies?.clock();
    if (!c) return;
    timeIn.value = String(Math.round(c.minutes / 5) * 5);
    $("time-out").textContent = clockText(c.minutes);
  };
  const chooseSky = (p: { sky?: SkyChoice; time?: string; date?: string; toward?: SkyWeather | null; mix?: number }): boolean => {
    if (!skies) return false;
    const patch: Partial<SkyState> = {};
    // A fresh sky ends a roll-in; `toward` starts one and `mix` moves along it.
    if (p.sky && SKY_CHOICES.includes(p.sky)) Object.assign(patch, { sky: p.sky, toward: undefined, mix: undefined });
    if (p.toward === null) Object.assign(patch, { toward: undefined, mix: undefined });
    else if (isWeather(p.toward)) Object.assign(patch, { toward: p.toward, mix: 0 });
    if (typeof p.mix === "number") patch.mix = Math.min(1, Math.max(0, p.mix));
    const minutes = parseClock(p.time);
    if (minutes !== null) patch.minutes = minutes;
    if (p.date && /^\d{4}-\d{2}-\d{2}$/.test(p.date)) patch.date = p.date;
    // A time or a date asks for a sky that has them: "filmed" is one morning, and "live" is now.
    const next = patch.sky ?? skies.state.sky;
    if ((patch.minutes !== undefined || patch.date) && (next === "filmed" || next === "live")) patch.sky = "clear";
    // The filmed morning is a photograph's sky, not a weather: a roll-in starts from a cloudy one.
    if (patch.toward && (patch.sky ?? skies.state.sky) === "filmed") patch.sky = "cloudy";
    skies.set(patch);
    store.set("sky", skies.state.sky);
    store.set("sky-minutes", String(skies.state.minutes));
    showSky();
    return true;
  };
  const relabelSky = () => {
    const nl = lang === "nl";
    $("sky-label").textContent = nl ? "Lucht" : "Sky";
    const names: Record<SkyChoice, string> = nl
      ? { filmed: "Gefilmd, 30 nov", live: "Live", clear: "Helder", cloudy: "Bewolkt", rain: "Regen", fog: "Mist", storm: "Storm" }
      : { filmed: "Filmed, 30 Nov", live: "Live", clear: "Clear", cloudy: "Cloudy", rain: "Rain", fog: "Fog", storm: "Storm" };
    for (const b of document.querySelectorAll<HTMLElement>("[data-sky]")) b.textContent = names[b.dataset.sky as SkyChoice];
    $("time-label").textContent = nl ? "Tijd op de molen" : "Time at the mill";
    const times: Record<PresetTime, string> = nl ? { sunrise: "Ochtend", noon: "Middag", golden: "Gouden uur", night: "Nacht" } : { sunrise: "Sunrise", noon: "Noon", golden: "Golden hour", night: "Night" };
    for (const b of document.querySelectorAll<HTMLElement>("[data-time]")) b.textContent = times[b.dataset.time as PresetTime];
  };
  const wireSkyPanel = (control: SkyControl) => {
    skies = control;
    for (const b of document.querySelectorAll<HTMLElement>("[data-sky]")) b.addEventListener("click", () => chooseSky({ sky: b.dataset.sky as SkyChoice }));
    for (const b of document.querySelectorAll<HTMLElement>("[data-time]")) {
      b.addEventListener("click", () => chooseSky({ time: clockText(presetMinutes(control.clock().date)[b.dataset.time as PresetTime]) }));
    }
    // A drag asks many times a frame: the sky is rebuilt once a frame.
    let asked = false;
    timeIn.addEventListener("input", () => {
      $("time-out").textContent = clockText(Number(timeIn.value));
      if (asked) return;
      asked = true;
      requestAnimationFrame(() => { asked = false; chooseSky({ time: clockText(Number(timeIn.value)) }); });
    });
    relabelSky();
    showSky();
  };
  const rpmIn = $<HTMLInputElement>("rpm-in"), headingIn = $<HTMLInputElement>("heading-in");
  rpmIn.value = String(rig.drive.targetRpm);
  rpmIn.addEventListener("input", () => rig.drive.setTargetRpm(Number(rpmIn.value)));
  headingIn.value = String(Math.round(yawToHeading(rig.drive.capYaw)));
  headingIn.addEventListener("input", () => rig.drive.setHeading(Number(headingIn.value)));
  const schemeNote = $("scheme-note");
  const setScheme = (s: Scheme) => {
    scheme = s;
    store.set("scheme", s);
    for (const b of document.querySelectorAll<HTMLElement>("[data-scheme]")) b.setAttribute("aria-checked", String(b.dataset.scheme === s));
    schemeNote.textContent = s === "A"
      ? "A: one finger looks around, two fingers move along the track, pinch zooms."
      : "B: one finger left/right moves along the track, up/down tilts; two fingers look around; pinch zooms.";
  };
  for (const b of document.querySelectorAll<HTMLElement>("[data-scheme]")) b.addEventListener("click", () => setScheme(b.dataset.scheme as Scheme));
  setScheme(scheme);

  // Parts explain themselves; captions say what each view shows.
  // A glow over a batched or baked part follows its nearest moving node (the batches' own grouping).
  let moving: Set<Object3D> | null = null;
  const glowAnchor = (o: Object3D) => anchorOf(o, (moving ??= new Set([...rig.movers(), ...swings.nodes()])), mill.root);
  const highlighter = new Highlighter(undefined, glowAnchor);
  // For the clash gate's stills: two more colours (Okabe–Ito orange, blue) and a marker.
  const hiA = new Highlighter(0xe69f00, glowAnchor), hiB = new Highlighter(0x0072b2, glowAnchor);
  view.scene.add(highlighter.warm); // the glow pulse's material, compiled by the warm pass (hidden: never drawn)
  const marker = new Mesh(new SphereGeometry(0.03, 16, 12), new MeshBasicMaterial({ color: 0xd55e00, depthTest: false }));
  marker.renderOrder = 10;
  marker.visible = false;
  view.scene.add(marker);
  const card = new PartCard($("part-card"), mill, rig);
  const caption = new Caption($("caption"));
  const relight = () => {
    if (exploder.active) { highlighter.clear(); return; } // no glow on the opened mill (it would stand where the parts were)
    // A picked part glows while its card is open.
    if (card.id) { pulsedFor = null; highlighter.set([mill.parts.get(card.id)!].filter(Boolean), 0.45); return; }
    // A caption points at what the view shows with one short pulse; the parts keep their true colours once it fades.
    if (caption.visible && trackCaptionParts && trackCaptionParts !== pulsedFor) {
      pulsedFor = trackCaptionParts;
      highlighter.pulse(trackCaptionParts.map((id) => mill.parts.get(id)!).filter(Boolean));
      return;
    }
    if (!caption.visible) pulsedFor = null;
    if (!highlighter.pulsing) highlighter.clear();
  };
  let trackCaptionParts: readonly string[] | null = null;
  let pulsedFor: readonly string[] | null = null;
  caption.onChange = (ids) => { trackCaptionParts = ids; relight(); };
  card.onClose = relight;
  card.onHeightChange = (h) => {
    const vh = canvas.clientHeight || window.innerHeight;
    camera.setViewOffsetY(sheetViewOffsetPx(h, vh, card.isMobileSheet()));
  };
  $("info-btn").addEventListener("click", () => (caption.visible ? caption.hide() : caption.show(tour.track.id, 0)));
  const setLang = (l: Lang) => {
    lang = l;
    store.set("lang", l);
    document.documentElement.lang = l;
    card.lang = caption.lang = l;
    for (const b of document.querySelectorAll<HTMLElement>("[data-lang]")) b.setAttribute("aria-checked", String(b.dataset.lang === l));
    drawList();
    for (const hs of hots) hs.el.querySelector("span")!.textContent = trackTitle(tracks.find((t) => t.id === hs.id)!, l);
    $("free-btn-label").textContent = l === "nl" ? "Vrij" : "Free";
    $("recenter-label").textContent = l === "nl" ? "Midden" : "Re-center view";
    $("back-track-label").textContent = l === "nl" ? "Terug op pad" : "Back to track";
    $("alt-up-label").textContent = l === "nl" ? "OP" : "UP";
    $("alt-down-label").textContent = l === "nl" ? "NEER" : "DOWN";
    relabelWind();
    relabelSky();
    $("explode-btn").setAttribute("aria-label", explodeWords(l).button);
    dock?.relabel(l);
    hudDirty = true;
    if (card.id) card.show(card.id);
    if (caption.visible) caption.show(tour.track.id, 0);
  };
  for (const b of document.querySelectorAll<HTMLElement>("[data-lang]")) b.addEventListener("click", () => setLang(b.dataset.lang as Lang));
  const freeIn = $<HTMLInputElement>("free-in");
  const freeBtn = $<HTMLButtonElement>("free-btn");
  const recenterBtn = $<HTMLButtonElement>("recenter-btn");
  const recenterNeedle = $("recenter-needle");
  const backTrackBar = $("back-track-bar");
  const backTrackBtn = $<HTMLButtonElement>("back-track-btn");
  const backTrackName = $("back-track-name");
  const altRocker = $("alt-rocker");
  const clashGlowL = $("clash-glow-l");
  const clashGlowR = $("clash-glow-r");
  freeIn.addEventListener("change", () => (freeIn.checked ? requestFree() : leaveFree()));
  freeBtn.addEventListener("click", () => { hideHint(); requestFree(); });
  backTrackBtn.addEventListener("click", () => leaveFree());
  recenterBtn.addEventListener("click", () => { hideHint(); camera.handler.recenter?.(); });
  const hotIn = $<HTMLInputElement>("hot-in");
  hotIn.checked = hotspotsOn;
  hotIn.addEventListener("change", () => { hotspotsOn = hotIn.checked; store.set("hotspots", hotspotsOn ? "on" : "off"); });
  $("clean-btn").addEventListener("click", () => { openSheet(panelEl, false); document.body.classList.add("clean"); });
  // The builders' rows (touch scheme A/B, the grey model, the model file and its console notes) only with ?dev: the
  // release's sheet is the visitor's (7 Dec: draft cut 1 filmed them in the mill sheet).
  if (new URLSearchParams(location.search).has("dev")) for (const el of document.querySelectorAll<HTMLElement>("[data-dev]")) el.hidden = false;
  $("model-note").textContent = mill.source === "glb"
    ? `Model: ${mill.url}${report.length ? ` · ${report.length} note${report.length > 1 ? "s" : ""} in the console` : ""}`
    : "Model: a stand-in drawn in code, until the grey mill is exported. Every wheel has its true tooth count and ratio.";

  const syncFreeHud = (isFree: boolean) => {
    const touch = matchMedia("(pointer: coarse)").matches;
    freeIn.checked = isFree;
    document.body.classList.toggle("free", isFree);
    stick.hidden = !isFree || !touch;
    altRocker.hidden = !isFree || !touch;
    backTrackBar.hidden = !isFree;
    if (!isFree) {
      clashGlowL.style.opacity = "0";
      clashGlowR.style.opacity = "0";
    } else {
      caption.hide();
      hideHint();
    }
    hudDirty = true;
  };
  const overviewBtn = $<HTMLButtonElement>("overview-btn");
  const overviewBar = $("overview-bar");
  const overviewShellEl = $("overview-shell");
  const overviewListBtn = $<HTMLButtonElement>("overview-list-btn");
  const overviewCard = $("overview-card");
  const ovDot = $("ov-dot"), ovSec = $("ov-sec"), ovName = $("ov-name"), ovBlurb = $("ov-blurb");
  const ovFly = $<HTMLButtonElement>("ov-fly"), ovAll = $<HTMLButtonElement>("ov-all"), ovClose = $<HTMLButtonElement>("ov-close");

  function setOverviewShell(mode: OverviewShellMode): void {
    overviewStage.setShell(mode);
    for (const b of overviewShellEl.querySelectorAll<HTMLButtonElement>("button[data-shell]")) {
      b.setAttribute("aria-checked", String(b.dataset.shell === mode));
    }
  }

  function selectOverviewTrack(id: string | null): void {
    overviewStage.select(id);
    const t = id ? trackList.find((x) => x.id === id) ?? null : null;
    if (!t) {
      overviewCard.hidden = true;
      document.body.classList.remove("ov-card-open");
      camera.setViewOffsetY(0);
      hudDirty = true;
      return;
    }
    ovDot.style.background = overviewTrackHex(t);
    ovSec.textContent = sectionName(t.section, lang);
    ovName.textContent = trackTitle(t, lang);
    ovBlurb.textContent = lang === "en" ? t.blurb ?? "" : t.label;
    ovFly.textContent = lang === "nl" ? "Vlieg hierheen →" : "Fly here →";
    ovAll.textContent = lang === "nl" ? "Alle banen" : "All tracks";
    overviewCard.hidden = false;
    document.body.classList.add("ov-card-open");
    const isMob = window.innerWidth <= 600;
    const vh = canvas.clientHeight || window.innerHeight;
    camera.setViewOffsetY(sheetViewOffsetPx(overviewCard.getBoundingClientRect().height, vh, isMob));
    hudDirty = true;
  }

  const syncOverviewHud = (isOverview: boolean) => {
    document.body.classList.toggle("overview", isOverview);
    overviewBtn.setAttribute("aria-pressed", String(isOverview));
    overviewBar.hidden = !isOverview;
    if (isOverview) {
      card.hide();
      caption.hide();
      hideHint();
      openSheet(listEl, false);
      openSheet(panelEl, false);
      overviewStage.enter();
      setOverviewShell(overviewStage.shell);
      overviewStage.syncCap(rig.capFrame());
    } else {
      overviewCard.hidden = true;
      document.body.classList.remove("ov-card-open");
      overviewStage.exit();
      camera.setViewOffsetY(0);
    }
    listBody.querySelector<HTMLElement>("[data-overview]")?.classList.toggle("on", isOverview);
    hudDirty = true;
  };

  function enterOverview(instant = false): void {
    if (camera.mode === "overview") return;
    dropExplode();
    camera.setMode("overview", { instant });
  }

  function leaveOverview(trackId?: string, instant = false): void {
    if (camera.mode !== "overview") return;
    camera.setMode("tour", { trackId: trackId ?? tour.track.id, instant });
  }

  overviewBtn.addEventListener("click", () => (camera.mode === "overview" ? leaveOverview() : enterOverview()));
  overviewListBtn.addEventListener("click", () => openSheet(listEl, true));
  ovAll.addEventListener("click", () => { selectOverviewTrack(null); openSheet(listEl, true); });
  ovClose.addEventListener("click", () => selectOverviewTrack(null));
  ovFly.addEventListener("click", () => {
    const id = overviewStage.selected;
    if (id) { selectOverviewTrack(null); go(id); }
  });
  for (const b of overviewShellEl.querySelectorAll<HTMLButtonElement>("button[data-shell]")) {
    b.addEventListener("click", () => setOverviewShell(b.dataset.shell as OverviewShellMode));
  }

  camera.onModeChange((next) => {
    syncFreeHud(next === "free");
    syncOverviewHud(next === "overview");
    dock.setFree(next === "free");
  });

  // The exploded view (r13): the button beside Overview and the dock. While the dock is open the camera is the explode
  // orbit or the free camera; anywhere else (a track, the overview) closes it first.
  const explodeBtn = $<HTMLButtonElement>("explode-btn");
  const syncExplodeHud = (on: boolean) => {
    document.body.classList.toggle("exploding", on);
    explodeBtn.setAttribute("aria-pressed", String(on));
    hudDirty = true;
  };
  /** Closed at once, the camera left where it is: for whoever is about to take it somewhere. */
  const dropExplode = () => {
    if (!dock.open) return;
    dock.hide();
    exploder.set(0);
    free.open = false;
    syncExplodeHud(false);
  };
  function enterExplode(play: boolean, instant = false): void {
    if (dock.open) return;
    switching = null;
    switchEl.hidden = true;
    card.hide();
    caption.hide();
    hideHint();
    openSheet(listEl, false);
    openSheet(panelEl, false);
    feed?.open(false);
    if (camera.mode === "overview") selectOverviewTrack(null);
    camera.setMode("explode", { instant });
    // Once the camera is out and still, cut and compile the pieces; then play.
    const ready = new Promise<void>((done) => window.setTimeout(() => {
      if (!dock.open || loading.phase !== "ready") { done(); return; }
      exploder.prepare(view.renderer, view.camera, view.scene).then(done, (e) => { console.error("exploded view:", e); done(); });
    }, instant ? 0 : 750));
    dock.show(play, play ? ready : undefined);
    syncExplodeHud(true);
  }
  /** The mill has closed up: back to the tour. */
  const leftExplode = () => {
    dropExplode();
    if (camera.mode === "explode" || camera.mode === "free") camera.setMode("tour", { trackId: tour.track.id });
  };
  const dock: ExplodeDock = new ExplodeDock($("explode-bar"), {
    get: () => exploder.get(),
    set: (a) => exploder.set(a),
    toggleFree: () => (camera.mode === "free" ? camera.setMode("explode") : requestFree()),
    leave: () => (exploder.get() > 0 ? dock.closeUp() : leftExplode()),
    left: leftExplode,
  });
  explodeBtn.addEventListener("click", () => { if (!dock.open) enterExplode(true); else if (exploder.get() > 0) dock.closeUp(); else leftExplode(); });
  // ?explode=0.6 opens the page on it, held there.
  if (exploder.get() > 0) revealHooks.push(() => { const a = exploder.get(); enterExplode(false, true); exploder.set(a); });

  function enterFree(): void {
    if (camera.mode === "free") return;
    camera.setMode("free");
  }
  function leaveFree(trackId?: string): void {
    if (camera.mode !== "free") return;
    if (dock.open) { camera.setMode("explode"); return; } // opened, the way back is to the orbit round it
    // Without an explicit trackId, return smoothly to the NEAREST track (design note, 2 Dec).
    camera.setMode("tour", trackId ? { trackId } : undefined);
  }

  // Feed and collect (ui/feed.ts, WP-32), from the runner tracks and the kapperij, when the simulation runs. "Watch"
  // brings the charge into view: over the open pair's curb (its track never shows more than 4% of the bed on a phone:
  // the free camera, standing where it's clear and sees the bed), or along the Red Room's and the kapperij's tracks to
  // where their bed or tub fills most of the view (measured: 26% at 0.4, 17% at the start).
  /** The middle of the part of the view the feed sheet leaves visible (ndc y): a phone's sheet spans the bottom. */
  const visibleNdcY = () => {
    const p = $("feed");
    if (p.hidden) return 0;
    const r = p.getBoundingClientRect();
    return r.left <= 1 && r.right >= innerWidth - 1 ? 1 - r.top / innerHeight : 0;
  };
  /**
   * A close look (the free camera): round the subject, the clear stance (bearings × stances) whose worst view over the
   * moving parts' positions (`poses`, each applied and undone) sees most of its sample points (at least a third), no
   * steeper than 72° down once aimed, nearest the current view on a tie; it looks at the middle of what it sees, aimed so
   * that sits in the middle of the part of the view the sheet leaves.
   */
  const closeLook = (axis: Vector3, stances: [number, number][], points: (bearing: number) => Vector3[], poses: (() => () => void)[] = [() => () => {}]) => {
    const here = view.camera.position, base = Math.atan2(here.x - axis.x, -(here.z - axis.z));
    const fov = (view.camera.fov * Math.PI) / 180, lift = Math.atan(visibleNdcY() * Math.tan(fov / 2));
    let best: { eye: Vector3; at: Vector3; score: number } | null = null;
    for (let k = 0; k < 16; k++) {
      const b = base + (k % 2 ? 1 : -1) * Math.ceil(k / 2) * (Math.PI / 8);
      for (const [rad, y] of stances) {
        const eye = new Vector3(axis.x + Math.sin(b) * rad, y, axis.z - Math.cos(b) * rad);
        if (probe.clearance(eye, 1) < 0.25) continue;
        const pts = points(b);
        let worst = Infinity, seen: Vector3[] = [];
        for (const pose of poses) {
          const undo = pose();
          const s = pts.filter((p) => probe.sees(eye, p, 0.05));
          undo();
          if (s.length < worst) { worst = s.length; seen = s; }
        }
        if (worst < pts.length / 3) continue;
        const at = seen.reduce((s, p) => s.add(p), new Vector3()).multiplyScalar(1 / seen.length);
        const pitch = Math.atan2(at.y - eye.y, Math.hypot(at.x - eye.x, at.z - eye.z)) - lift;
        if (pitch < (-72 * Math.PI) / 180) continue;
        if (!best || worst > best.score) best = { eye, score: worst, at };
      }
    }
    if (!best) return;
    const look = best.at.clone();
    if (lift) {
      // The optical axis below the subject by the angle that puts it at the visible part's middle.
      const dir = look.clone().sub(best.eye), flat = Math.hypot(dir.x, dir.z);
      const pitch = Math.atan2(dir.y, flat) - lift;
      look.copy(best.eye).add(new Vector3((dir.x / flat) * Math.cos(pitch), Math.sin(pitch), (dir.z / flat) * Math.cos(pitch)));
    }
    enterFree();
    free.placeAt(best.eye, new Quaternion().setFromRotationMatrix(new Matrix4().lookAt(best.eye, look, new Vector3(0, 1, 0))), view.camera.fov);
  };
  // "Watch" brings the charge into view: no track shows more than 4% of the open pair's bed on a phone, and the Red Room's
  // and the tub's lie under the sheet. Beds: stances round the curb (measured to see the whole Red Room bed: 1.5-2.4 m
  // out, 1.6-2.6 m up), 32 points on the bed's near side, scored at three positions of the turning runners. The tub:
  // anchored to part:tub (its bounds), stances round it above the rim, 13 points inside.
  const watchStation = (st: FeedStation) => {
    if (st === "tub") {
      const tub = mill.parts.get("tub");
      if (!tub) return;
      const box = new Box3().setFromObject(tub), c = box.getCenter(new Vector3()), r = Math.min(box.max.x - box.min.x, box.max.z - box.min.z) / 2;
      const top = box.max.y, floor = (tubCharge?.floorY ?? box.min.y + 0.2) + 0.1;
      closeLook(c, [[r + 0.8, top + 0.9], [r + 1.1, top + 1.3], [r + 0.6, top + 0.6]], () => [new Vector3(c.x, floor, c.z),
        ...Array.from({ length: 12 }, (_, i) => new Vector3(c.x + Math.sin(i * 0.5236) * r * (i % 2 ? 0.35 : 0.65), floor, c.z - Math.cos(i * 0.5236) * r * (i % 2 ? 0.35 : 0.65)))]);
      return;
    }
    const spindle = mill.parts.get(`spindle-${st}`), axis = spindle?.getWorldPosition(new Vector3());
    if (!spindle || !axis) return;
    const turn = (deg: number) => () => {
      const q0 = spindle.quaternion.clone();
      spindle.rotateY((deg * Math.PI) / 180);
      spindle.updateMatrixWorld(true);
      return () => { spindle.quaternion.copy(q0); spindle.updateMatrixWorld(true); };
    };
    closeLook(axis, [[1.8, 1.6], [2.1, 2.0], [1.5, 1.6], [1.8, 2.0], [2.1, 2.4], [1.6, 2.6], [2.4, 1.9]], (b) => {
      const out: Vector3[] = [];
      for (let i = 0; i < 8; i++) for (const r of [0.4, 0.65, 0.9, 1.1]) {
        const a = b + ((i - 3.5) / 3.5) * (70 * Math.PI / 180);
        out.push(new Vector3(axis.x + Math.sin(a) * r, 0.82, axis.z - Math.cos(a) * r));
      }
      return out;
    }, [turn(0), turn(60), turn(120)]);
  };
  const feed = sim && q.get("feed") !== "off" ? new FeedPanel({
    panel: $("feed"), button: $<HTMLButtonElement>("feed-btn"), badge: $("time-badge"), lang: () => lang,
    frame: () => sim!.client.poses.latest, send: (c) => sim!.client.send(c as Parameters<typeof sim.client.send>[0]), watch: watchStation,
    // A shovelful lands at the middle of the part of the view the sheet leaves.
    aim: (st) => (st === "tub" || !charges ? undefined : charges.aim(st, view.camera, visibleNdcY()) ?? undefined),
  }) : null;

  // Free-camera thumb stick (touch) & altitude rocker (▲ UP / ▼ DOWN).
  const stick = $("stick"), nub = stick.querySelector<HTMLElement>(".nub")!;
  stick.addEventListener("pointerdown", (e) => { stick.setPointerCapture(e.pointerId); moveStick(e); });
  stick.addEventListener("pointermove", (e) => { if (stick.hasPointerCapture(e.pointerId)) moveStick(e); });
  const endStick = () => { free.move.x = 0; free.move.y = 0; nub.style.transform = ""; };
  stick.addEventListener("pointerup", endStick);
  stick.addEventListener("pointercancel", endStick);
  function moveStick(e: PointerEvent): void {
    const r = stick.getBoundingClientRect();
    let x = (e.clientX - (r.left + r.width / 2)) / (r.width / 2), y = (e.clientY - (r.top + r.height / 2)) / (r.height / 2);
    const l = Math.hypot(x, y);
    if (l > 1) { x /= l; y /= l; }
    nub.style.transform = `translate(${x * 32}px, ${y * 32}px)`;
    free.move.x = -y;
    free.move.y = x;
  }
  const bindAlt = (id: string, dir: number) => {
    const btn = $<HTMLButtonElement>(id);
    const release = () => { btn.classList.remove("held"); if (free.move.z === dir) free.move.z = 0; };
    btn.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      try { btn.setPointerCapture(e.pointerId); } catch { /* synthetic pointers */ }
      btn.classList.add("held");
      free.move.z = dir;
    });
    btn.addEventListener("pointerup", release);
    btn.addEventListener("pointercancel", release);
    btn.addEventListener("lostpointercapture", release);
  };
  bindAlt("alt-up", 1);
  bindAlt("alt-down", -1);

  // The rail: where you are along the track; drag it to travel.
  const rail = $("rail"), railFill = $("rail-fill"), railKnob = $("rail-knob");
  // Until the opening view hands over (opening/after-reveal.mjs), the rail on screen is its own.
  const openingView = (window as unknown as { __millOpening?: { active?: boolean; handedOver?: boolean; asked?: number | null } }).__millOpening;
  const railU = (e: PointerEvent) => {
    const r = rail.querySelector(".line")!.getBoundingClientRect();
    return (e.clientX - r.left) / r.width;
  };
  rail.addEventListener("pointerdown", (e) => { leaveFree(); rail.setPointerCapture(e.pointerId); rail.classList.add("dragging"); tour.railTo(railU(e)); hideHint(); });
  rail.addEventListener("pointermove", (e) => { if (rail.hasPointerCapture(e.pointerId)) tour.railTo(railU(e)); });
  const railUp = () => { rail.classList.remove("dragging"); tour.railRelease(); };
  rail.addEventListener("pointerup", railUp);
  rail.addEventListener("pointercancel", railUp);
  rail.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") { e.stopPropagation(); e.preventDefault(); tour.travelImpulse(e.key === "ArrowLeft" ? -1.2 : 1.2); }
  });

  // First-run hint, by input kind.
  const hint = $("hint");
  const coarse = matchMedia("(pointer: coarse)").matches;
  hint.textContent = coarse
    ? "Drag anywhere to look 360° · scrub rail or two fingers to move · tap Free to roam"
    : "Drag to look 360° · scroll or ← → to move along · R re-center · F free camera";
  let hintTimer = 0;
  const hideHint = () => { window.clearTimeout(hintTimer); hint.classList.remove("show"); };
  // From the moment the view shows (the loading screen lifts), not from the page's start.
  // Never over a caption (release 13: the air orbit's stops drew "Drag anywhere…" across its caption): a caption showing
  // hides the hint, a track switch hides it, and the hint doesn't come up while a caption is on screen.
  revealHooks.push(() => { hintTimer = window.setTimeout(() => { if (!caption.visible) hint.classList.add("show"); }, 600); window.setTimeout(hideHint, 7000); });
  { const relit = caption.onChange; caption.onChange = (ids) => { if (ids) hideHint(); relit(ids); }; }

  const input = new Input($("stage"), {
    tour, free, controller: camera,
    mode: () => camera.mode,
    scheme: () => scheme,
    viewHeight: () => canvas.clientHeight || window.innerHeight,
    toggleList: () => {
      if (!overviewCard.hidden) { selectOverviewTrack(null); return; }
      if (card.id) { card.hide(); return; }
      const any = !listEl.hidden || !panelEl.hidden;
      if (any) openSheet(listEl, false);
      else openSheet(listEl, true);
    },
    toggleFree: () => (camera.mode === "free" ? leaveFree() : requestFree()),
    toggleOverview: () => (camera.mode === "overview" ? leaveOverview() : enterOverview()),
    toggleExplode: () => explodeBtn.click(),
    toggleUi: () => document.body.classList.toggle("clean"),
    recenter: () => { camera.handler.recenter?.(); },
    touched: hideHint,
    tap: (target, x, y) => {
      // In clean view a tap brings the interface back; in overview a tap picks a glowing 3D track path; otherwise smart part select/dismiss.
      if (document.body.classList.contains("clean")) { document.body.classList.remove("clean"); return; }
      if (dock.open) return; // (picking reads the mill where it stands closed)
      if (camera.mode === "overview") {
        const hitId = overviewStage.pickTrack(view.camera, canvas, x, y);
        if (hitId) {
          if (hitId === overviewStage.selected) { selectOverviewTrack(null); go(hitId); }
          else selectOverviewTrack(hitId);
        } else {
          selectOverviewTrack(null);
        }
        return;
      }
      const hot = target?.closest<HTMLElement>(".hot");
      if (hot?.dataset.id) { card.hide(); go(hot.dataset.id); return; }
      const id = pickPart(mill, view.camera, canvas, x, y);
      const decision = resolvePartTap(card.id, id);
      if (decision.action === "select") {
        caption.hide();
        card.show(decision.id);
        relight();
        // On mobile, if the tapped point would still sit behind or too close to the capped sheet after setViewOffsetY,
        // apply a gentle smooth pitch nudge so the tapped part stays clearly visible above the sheet (never snaps/blocks).
        if (card.isMobileSheet() && card.heightPx > 0) {
          const vh = canvas.clientHeight || window.innerHeight;
          const off = sheetViewOffsetPx(card.heightPx, vh, true);
          const nudge = partPitchNudgeRad(y, vh, card.heightPx, off, view.camera.fov);
          if (Math.abs(nudge) > 0.03) {
            if (camera.mode === "tour") tour.nudgePitch(nudge);
            else if (camera.mode === "free") free.nudgePitch(nudge);
          }
        }
      } else if (decision.action === "dismiss") {
        card.hide();
      }
    },
  });

  // ── Hotspots ───────────────────────────────────────────────────────────────────────────────────
  const hotLayer = $("hotspots");
  const hots = tracks.map((t) => {
    const el = document.createElement("button");
    el.className = "hot";
    el.innerHTML = "<span></span>";
    el.querySelector("span")!.textContent = trackTitle(t, lang);
    el.setAttribute("aria-label", `Go to: ${t.label}`);
    el.style.opacity = "0";
    el.dataset.id = t.id;
    // Pointer taps arrive through Input (so a drag that starts on a hotspot still looks around); this is for keys.
    el.addEventListener("click", (e) => { if (e.detail === 0) go(t.id); });
    hotLayer.append(el);
    return { id: t.id, el, visible: false, seen: false, w: 0, wKey: "" };
  });
  let hotCursor = 0;
  const tmp = new Vector3();
  function updateHotspots(): void {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const cam = view.camera;
    const camPos = cam.position;
    // One occlusion ray per frame, round-robin.
    const check = hots[hotCursor++ % hots.length];
    for (const hs of hots) {
      const show = hotspotsOn && !exploder.active && camera.mode === "tour" && !tour.busy && hs.id !== tour.track.id;
      if (!show) { hs.el.style.opacity = "0"; hs.el.style.pointerEvents = "none"; continue; }
      const p = tour.hotspotWorld(hs.id, tmp);
      const dist = p.distanceTo(camPos);
      if (hs === check) hs.seen = dist < 26 && probe.sees(camPos, p);
      const ndc = p.clone().project(cam);
      const on = hs.seen && ndc.z < 1 && Math.abs(ndc.x) < 0.92 && Math.abs(ndc.y) < 0.8;
      hs.el.style.opacity = on ? "1" : "0";
      hs.el.style.pointerEvents = on ? "auto" : "none";
      if (on) {
        const far = dist > 12;
        hs.el.classList.toggle("far", far);
        // A label that would run off the right edge runs leftwards from its dot instead (7 Dec, phone shaft-up: "Between
        // the wooden co…" ran off the screen). Its width is read only when its text or size changes.
        const key = `${far}|${hs.el.textContent}`;
        if (key !== hs.wKey) { hs.el.classList.remove("flip"); hs.w = hs.el.offsetWidth; hs.wKey = key; }
        const x = ((ndc.x + 1) / 2) * w, flip = x - 10 + hs.w > w - 8;
        hs.el.classList.toggle("flip", flip);
        hs.el.style.transform = `translate(${flip ? x + 10 - hs.w : x - 10}px, ${((1 - ndc.y) / 2) * h - 14}px)`;
      }
    }
  }

  // ── Loop ───────────────────────────────────────────────────────────────────────────────────────
  const fadeEl = $("fade"), secEl = $("track-sec"), nameEl = $("track-name"), rpmEl = $("rpm");
  const rpmOut = $("rpm-out"), headingOut = $("heading-out");
  let shownTrack = "";
  /** Held still (the clash gate's stills pose the machine by hand). */
  let frozen = false;
  /** Stage gates a pose holds at a given opening (W.pose gates): the frame loop leaves their rule alone. */
  const heldGates = new Set<string>();
  /** A camera held where a check puts it (holdCamera), or null for the tour's. */
  let camHold: { position: Vector3; quaternion: Quaternion; fov: number } | null = null;
  const lookDir = new Vector3(), lookAt = new Vector3();
  const eyeLast = new Vector3();
  const sky = new Sky();
  /** The far plane with the city in (m): past the ground's 34 km edge. */
  const CAMERA_FAR = 40000;
  /** The filmed morning's air with the city (IMG_2065, 8 Dec). The preset's haze, from 25 m at 0.0013 /m and no end to
   * it, washed everything out: De Kat's cap thatch 71 against the footage's 40 (44 with no haze), the next mill up the Zaan 119
   * against 70 (46). So it starts past De Kat, and past `farFrom` it thickens at 0.22 of that rate (~0.0003 /m, a ~10 km
   * visibility, which the far mill and houses give); farFrom puts everything beyond it where the far fit had it. */
  const FILMED_AIR = { start: 78, farFrom: 143, farScale: 0.22 };
  /** The sky dome's growth with the city (400 m → 30 km). Water further off than the dome mirrored the part of it below
   * the water plane, which the mirror clips: black streaks across the far lakes. */
  const DOME_WITH_CITY = 75;
  // The surroundings (render/city.ts, release 14): null until loaded, and with ?city=off.
  let city: City | null = null;
  /** The river's own square and its reach to the horizon: indoors the mirror still goes by the square (no extra passes). */
  let riverBoxes: { near: Box3; far: Box3 | null } | null = null;
  // The room's exposure for what is seen out of it (library.ts's uOutdoorGain, the sky's gain): a phone exposed for
  // the interior, so the windows near-blew. From the eye's room while the eye is enclosed, 1 outdoors; eased with the eye
  // (eye.ts: log light, ~1 s). A check turns `auto` off to hold its own value.
  let indoorsNow = false;
  const outdoor = {
    auto: true, target: 1, current: 1,
    apply(v: number) { this.current = v; libraryOutdoorGain.value = v; sky.gain.value = v; },
    get value() { return this.current; },
    /** A check's own value: held (auto off) until auto is set again. */
    set value(v: number) { this.auto = false; this.apply(v); },
  };
  // Indoors: inside the base below the stage, or inside the shed or the drying shed (the baked light picks an interior area).
  const indoorBoxes = ["shed", "drying-shed"].map((id) => mill.parts.get(id)).filter((n): n is NonNullable<typeof n> => !!n).map((n) => new Box3().setFromObject(n));
  const baseNode = mill.parts.get("base"), baseBox = baseNode ? new Box3().setFromObject(baseNode) : null;
  // The near plane outdoors (7 Dec, draft 2's flicker): a wall's skin and its lining's back sit 8–14 mm apart (base, weeg),
  // and at 60 m a 0.05 m near plane leaves the 24-bit depth buffer ~4 mm a step: they fought. Outside the building the near
  // plane goes out with the eye's clearance: its distance to the building's box (the exploded view's reach added while it's
  // open), and its height over the land and water; a quarter of that, from the camera's own near up to 2 m.
  const nearRoom = (() => {
    const shell = new Box3(), part = new Box3();
    let ground = -Infinity;
    for (const n of mill.parts.values()) {
      part.setFromObject(n);
      if (part.isEmpty()) continue;
      const size = part.getSize(new Vector3());
      // Wide and flat: the water, the land, the quays (their top is the ground's height). Wide and tall: the skyline card
      // round the horizon, which is no one's near neighbour.
      if (Math.max(size.x, size.z) > 40) { if (size.y < 6) ground = Math.max(ground, part.max.y); }
      else shell.union(part);
    }
    const open = shell.clone().expandByVector(new Vector3(10, 0, 10)); open.max.y += 15;
    const room = (p: Vector3, exploded: boolean) => {
      const d = Math.min((exploded ? open : shell).distanceToPoint(p), Number.isFinite(ground) ? p.y - ground : Infinity);
      return d > 0 ? d : 0;
    };
    return Object.assign(room, { shell, ground });
  })();
  const stageTop = mill.anchors.get("stage-floor")?.getWorldPosition(new Vector3()).y ?? 6.8;
  const indoorsAt = (p: Vector3) => {
    if (baseBox) {
      const c = baseBox.getCenter(new Vector3()), r = baseBox.getSize(new Vector3()).x / 2;
      if (Math.hypot(p.x - c.x, p.z - c.z) < r && p.y < stageTop) return true;
    }
    return indoorBoxes.some((b) => b.containsPoint(p));
  };
  /**
   * The baked light's indoors test: is the eye ENCLOSED (shafts.ts: seven of eight level rays meet a wall within 10 m)?
   * Not indoorsAt: the shed part's box reaches over the whole mill (−6.5…16.2 m across, up to 9.5 m), so on the stage
   * indoorsAt said "indoors" and, once the light followed the eye (5 Dec), the gallery lit with the drive floor's bake.
   */
  const enclosedAt = (p: Vector3) => enclosed(p, (q, d, far) => probe.hit(q, d, far));
  // Release 12: or standing in an interior room's box (eye.ts inRoom; the whole-mill bake's room_exposures, gated by
  // tools/room-boxes.mjs never to reach outside its walls). The eye, the windows, the area and the shafts all go by it.
  const bakeIndoorsAt = (p: Vector3) => enclosedAt(p) || (eye?.inRoom(p) ?? false);
  // The light shafts (shafts.ts): drawn while the eye is enclosed, tested every 10 frames.
  const updateCourses = courseLod(mill.root);
  let updateThatch: ReturnType<typeof modelThatch> | undefined;
  let shafts: LightShafts | null = null;
  let captionDue = false;
  let hudDirty = false;
  revealHooks.push(() => window.setTimeout(() => { if (shownTrack && !caption.visible && !card.id && !dock.open) caption.show(tour.track.id); }, 7600));
  const stats = { frames: 0, cpu: [] as number[], dt: [] as number[] };
  let last = performance.now();
  const compass = (d: number) => ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.round(d / 45) % 8];

  function frame(now: number): void {
    const t0 = performance.now();
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (sim) {
      const scene = frozen ? null : sim.render(now);
      // The reeds' wind (library.ts, LIB_SWAY): the simulation's hub wind, gusts and all, brought down to their height
      // (the log profile's ratio, ~0.6 at a metre against the hub's 12), eased over ~0.3 s.
      if (scene) {
        const hw = scene.frame.mill.hubWind, k = Math.min(1, dt / 0.3);
        libraryWind.speed.value += (hw.speed * 0.6 - libraryWind.speed.value) * k;
        if (hw.speed > 0.05) {
          const d = libraryWind.dir.value;
          d.x += (hw.east / hw.speed - d.x) * k; d.y += (-hw.north / hw.speed - d.y) * k; // world z is south
          d.normalize();
        }
      }
      if (scene) swings.fromSim(scene.frame.mill.brake.lift, scene.frame.machinery.engaged);
      if (scene) sailCloth.apply(scene.frame.mill.cloth);
      // Chalk dust where the runners grind (dust.ts), from the simulation's runnerDust; held with everything else when
      // frozen (a proof's same instant with and without it).
      if (!frozen) dustCloud?.update(dt, scene?.dust);
      // The charge on the beds (render/charge.ts): what's been fed and how far it's ground, from the sim's bed maps.
      if (scene) charges?.update(scene.maps, scene.chunks, scene.mapsVersion, scene.dust);
      if (scene) tubCharge?.update(scene.frame.tub, scene.events.filter((e): e is ChipBurst => e.type === "chip-spray"), dt, performance.now());
    } else if (!frozen) rig.update(dt);
    if (!frozen) libraryWind.time.value += dt; // the sway's clock stops while the machine is held still
    input.update(dt);
    highlighter.update(dt);
    feed?.tick();
    library.update(dt);
    // A cut (the camera jumped: a track's start, the free camera placed): the eye is adapted at once, not eased.
    const cut = eyeLast.distanceToSquared(view.camera.position) > 1.5 * 1.5;
    eyeLast.copy(view.camera.position);
    // Opened (the exploded view), there is no inside: the eye keeps the outdoors' exposure wherever it stands.
    if (stats.frames % 10 === 0 || cut) indoorsNow = exploder.get() === 0 && bakeIndoorsAt(view.camera.position);
    if (eye && (stats.frames % 10 === 0 || cut)) eye.update(view.camera.position, indoorsNow, cut);
    if (shafts) {
      shafts.setIndoors(indoorsNow);
      shafts.update(dt); // a view effect, not the machine: it eases even while a check holds the machine still
    }
    if (outdoor.auto) {
      outdoor.target = indoorsNow ? outdoorGainOf(eye?.room?.id ?? null) : 1;
      const v = outdoor.current, t = outdoor.target;
      if (v !== t) outdoor.apply(Math.abs(t - v) < 1e-3 || cut ? t : ease(v, t, 1 - Math.exp(-dt / EYE_TAU)));
    }
    if (cut) eye?.snap();
    eye?.tick(dt);
    // (Not while opened: the exploded pieces are made from what is drawn.)
    if (baked && !exploder.active && !dock.open && stats.frames % 10 === 0) {
      // The area the view is about: where the camera stands, and the first surface along its centre ray.
      const at = view.camera.position, fwd = view.camera.getWorldDirection(lookDir);
      const hit = probe.hit(at, fwd, 30, true); // through glass: looking in at the Red Room, the view is about the room
      baked.update(at, lookAt.copy(at).addScaledVector(fwd, Number.isFinite(hit) ? hit : 30), indoorsNow);
    }
    if (loading.phase === "data") tickLoad();
    if (loading.phase !== "ready") tour.idle = 0; // the attract drift counts from the reveal: the view opens at its start
    if (switching) tickSwitch();
    if (planner) {
      // A new track: its materials first (planned a slice at a time if it isn't yet; reordered again when it is).
      if (camera.mode === "tour" && tour.track.id !== plannedFor) { planSoon(tour.track.id); reorder(); }
      // The free camera goes anywhere: every 1.5 s, what it sees from where it is goes first.
      if (camera.mode === "free" && stats.frames % 90 === 0) {
        const fpx = view.renderer.getDrawingBufferSize(new Vector2()).y / (2 * Math.tan((view.camera.fov * Math.PI) / 360));
        const here = planner.scoreNow([{ position: view.camera.position.clone(), fpx }]);
        const seen = [...here].filter(([, w]) => w > 0).sort((a, b) => b[1] - a[1]).map(([k]) => k);
        plannedFor = "";
        const rest = streamOrder(tour.track.id, plans, centres).order.filter((k) => !seen.includes(k));
        library.prioritize([...seen, ...rest], seen.length);
      }
      // The checks and the perf gate read the first view's state here: "colours" until it's in.
      if (looks.library === "colours" && library.status.firstViewAt !== null) looks.library = "first view";
    }
    // The exploded view's play, before the camera that follows its amount.
    dock.update(dt);
    free.open = exploder.active;
    const cam = view.camera;
    // The stage gate by the cap's yaw (a jump, as a still poses it, settles it at once).
    for (const [id, g] of gates) if (!heldGates.has(id)) g.update(capYawDeg(), dt);
    if (camHold) {
      // A held camera (tools/proof.mjs: a solved camera from the footage): exactly there, whatever the tour does.
      cam.position.copy(camHold.position);
      cam.quaternion.copy(camHold.quaternion);
      if (cam.fov !== camHold.fov) { cam.fov = camHold.fov; cam.updateProjectionMatrix(); }
    } else {
      camera.update(dt);
      camera.apply(cam, canvas.clientWidth || window.innerWidth, canvas.clientHeight || window.innerHeight);
    }
    // The exploded view, once the mill is whole (batched, its light in): everything where its amount says.
    const exploded = loading.phase === "ready" && (!baked?.areas.length || baked.status.active !== null) && exploder.apply();
    {
      // The tour, free and overview cameras set their own near every frame; a held camera keeps the tour's default.
      const base = camHold ? 0.05 : cam.near, room = nearRoom(cam.position, exploder.get() > 0);
      const want = Math.min(2, Math.max(base, room / 4));
      if (want !== cam.near) { cam.near = want; cam.updateProjectionMatrix(); }
    }
    const restoreReedSurfaces = updateThatch && updateCourses(cam.position, !greyIn.checked && !exploded);
    updateThatch?.(cam.position, !greyIn.checked && !exploded);
    // The other mills face De Kat's wind and turn with its rotor (look only: nothing here reaches the simulation).
    city?.wind(rig.drive.capYaw, rig.drive.sailAngle);
    if (riverBoxes) {
      // The far plane out past the horizon; the near plane is the eye's clearance (above).
      if (cam.far !== CAMERA_FAR) { cam.far = CAMERA_FAR; cam.updateProjectionMatrix(); }
      if (mirror && riverBoxes.far) mirror.bounds.copy(indoorsNow ? riverBoxes.near : riverBoxes.far);
    }
    sky.follow(cam);
    skies?.step(dt, cam, indoorsNow, cut);
    if (mirror) {
      // What the water shows changes as batches swap and baked copies come and go: retag now and then.
      if (stats.frames % 60 === 0) retagMirror?.();
      cam.updateMatrixWorld();
      const on = mirror.wanted(cam);
      libraryMirror.on.value = on ? 1 : 0;
      if (on) {
        mirror.render(view.renderer, view.scene, cam);
        libraryMirror.texture.value = mirror.target.texture;
        libraryMirror.matrix.value.copy(mirror.textureMatrix);
      }
    }
    // The track's visible set (visible.ts): only while the camera rides an outdoor track, settled (no flight, no fade,
    // not the free camera, not a held proof camera), and only for this render.
    if (camera.mode === "overview") overviewStage.syncCap(rig.capFrame());
    const culled = visibleSet && !exploded && camera.mode === "tour" && !camHold && !tour.transition && tour.fade === 0 ? visibleSet.hide(view.scene, tour.track.id) : null;
    // Opened, the light in the dusty air and the runners' chalk have no room to hang in: not drawn.
    const unhoused = exploded ? [dustCloud?.points, ...view.scene.getObjectsByProperty("name", "light-shafts")].filter((o): o is Object3D => !!o?.visible) : [];
    for (const o of unhoused) o.visible = false;
    view.renderer.render(view.scene, cam);
    for (const o of unhoused) o.visible = true;
    culled?.restore();
    restoreReedSurfaces?.();
    // Interface.
    fadeEl.style.opacity = String(camera.fade());
    if (dock.open) {
      if (hudDirty) {
        hudDirty = false;
        const w = explodeWords(lang);
        secEl.textContent = w.title;
        nameEl.textContent = camera.mode === "free" ? w.freeOn : w.whole;
        for (const b of listBody.querySelectorAll<HTMLElement>(".trk[data-id]")) b.classList.remove("on");
      }
      recenterBtn.hidden = true;
    } else if (camera.mode === "overview") {
      if (hudDirty) {
        hudDirty = false;
        const selT = overviewStage.selected ? trackList.find((t) => t.id === overviewStage.selected) : null;
        secEl.textContent = lang === "nl" ? "Overzicht" : "Overview";
        nameEl.textContent = selT
          ? trackTitle(selT, lang)
          : lang === "nl"
            ? `Hele molen · ${trackList.length} banen`
            : `Whole mill · ${trackList.length} tracks`;
        for (const b of listBody.querySelectorAll<HTMLElement>(".trk[data-id]")) {
          b.classList.toggle("on", b.dataset.id === overviewStage.selected);
        }
      }
      recenterBtn.hidden = true;
    } else if (camera.mode === "free") {
      if (hudDirty || stats.frames % 15 === 0) {
        hudDirty = false;
        const near = tour.nearestTrack(free.position);
        const nearTrack = trackList.find((t) => t.id === near.id) ?? tour.track;
        secEl.textContent = lang === "nl" ? "Vrije camera" : "Free camera";
        nameEl.textContent = `${sectionName(nearTrack.section, lang)} · ${lang === "nl" ? "beelden" : "views"}`;
        backTrackName.textContent = `· ${trackTitle(nearTrack, lang)}`;
      }
      const cStr = free.collision.strength;
      const side = free.collision.side;
      clashGlowL.style.opacity = cStr > 0.02 && side <= 0.25 ? String(Math.min(1, cStr * (0.65 - Math.min(0, side) * 0.5))) : "0";
      clashGlowR.style.opacity = cStr > 0.02 && side >= -0.25 ? String(Math.min(1, cStr * (0.65 + Math.max(0, side) * 0.5))) : "0";
      recenterBtn.hidden = true;
    } else {
      if (shownTrack !== tour.track.id || hudDirty) {
        const arrived = shownTrack !== "" && shownTrack !== tour.track.id;
        shownTrack = tour.track.id;
        hudDirty = false;
        feed?.setTrack(tour.track.id);
        feed?.relabel();
        secEl.textContent = sectionName(tour.track.section, lang);
        nameEl.textContent = trackTitle(tour.track, lang);
        if (arrived) { card.hide(); captionDue = true; hideHint(); }
        for (const b of listBody.querySelectorAll<HTMLElement>(".trk")) b.classList.toggle("on", b.dataset.id === shownTrack);
        rail.classList.toggle("loop", tour.track.kind === "loop");
        const u = new URL(location.href);
        u.searchParams.set("track", shownTrack);
        history.replaceState(null, "", u);
      }
      const showRecenter = camera.mode === "tour" && tour.needsRecenter() && !caption.visible && !card.id;
      recenterBtn.hidden = !showRecenter;
      if (showRecenter) {
        recenterNeedle.style.transform = `rotate(${((-tour.lookYawOffsetRad() * 180) / Math.PI).toFixed(1)}deg)`;
      }
    }
    const u = tour.track.kind === "loop" ? (((tour.s.value / tour.length) % 1) + 1) % 1 : Math.min(1, Math.max(0, tour.s.value / tour.length));
    if (!openingView?.active || openingView.handedOver) {
      const at = openingView?.asked ?? u;
      railKnob.style.left = `${at * 100}%`;
      railFill.style.width = `${at * 100}%`;
      rail.setAttribute("aria-valuenow", String(Math.round(at * 100)));
    }
    rpmEl.textContent = rig.drive.rpm.toFixed(1);
    rpmOut.textContent = `${(sim ? rig.drive.rpm : rig.drive.targetRpm).toFixed(1)} rpm`;
    const hd = yawToHeading(sim ? rig.drive.capYaw : rig.drive.targetCapYaw);
    headingOut.textContent = `${compass(hd)} ${Math.round(hd)}°`;
    // A new track's caption once its flight has landed (and the first one after the hint).
    if (captionDue && !tour.busy && camera.mode === "tour") { captionDue = false; caption.show(tour.track.id); }
    if (stats.frames % 15 === 0) card.tick();
    if (sim && stats.frames % 30 === 0) describeWind();
    if (stats.frames % 15 === 0) updateWhy();
    updateHotspots();
    // Planning (stream-plan.ts) in this frame's spare time: up to 4 ms while the frame stays under ~10 ms of work.
    if (planSlice) {
      // Behind the loading screen or a switch's loading panel nothing on screen moves: plan in big slices (release 8: in
      // spare time alone a slow frame left tracks unplanned for minutes, and a switch to one waited on its plan).
      // Release 9: once the opening track is planned (its first view set), the rest plan in small slices behind the
      // screen too, so the first view's own work isn't held behind 25 ms of planning a frame (planAll went 3.3 s → 7.5 s
      // with the new props; with 25 ms slices the reveal came ~2.4 s after release 8's on fewer bytes). The planner's
      // steps are small (stream-plan.ts RAYS_PER_STEP), so what remains after the reveal fits in a frame's spare time.
      if (switching || (loading.phase !== "ready" && !openingPlanDone)) planSlice(25);
      else if (loading.phase !== "ready") planSlice(6);
      else { const spare = 10 - (performance.now() - t0); if (spare > 1) planSlice(Math.min(4, spare)); }
    }
    stats.frames++;
    stats.cpu.push(performance.now() - t0);
    stats.dt.push(dt * 1000);
    if (stats.cpu.length > 600) { stats.cpu.shift(); stats.dt.shift(); }
    requestAnimationFrame(frame);
  }
  setLang(lang);
  window.addEventListener("resize", view.resize);
  new ResizeObserver(view.resize).observe(canvas);
  requestAnimationFrame((t) => { last = t; frame(t); });

  // Materials and light, after the first frame: the grey mill is on screen at once, its colours follow in a moment,
  // then every material's preview, then the full maps (3c, progressive loading): what this track sees first, biggest
  // on screen first, then the other tracks', nearest track first; a track change or the free camera reorders the rest.
  // Phones get the phone tier, desktops 1K (?tex=2k for 2K where it's served; ?tex=1k on a phone, a check's comparison).
  const phone = matchMedia("(pointer: coarse)").matches;
  const tier: Tier = q.get("tex") === "2k" ? "2k" : q.get("tex") === "1k" ? "1k" : phone ? "phone" : "1k";
  const library = new MaterialLibrary(view.renderer, tier);
  library.instant = true; // behind the loading screen: maps show as they land, nothing eases in after the reveal
  // The surroundings from open data: the city, the ground and the river to the horizon, in place of the photo skyline
  // card (?city=off keeps release 13's card and square of water). Loaded beside the mill; the first view doesn't wait.
  const cityStatus: { state: "off" | "loading" | "ready" | "failed"; ms: number; counts: City["counts"] | null } = { state: "off", ms: 0, counts: null };
  let cityReady: Promise<void> = Promise.resolve();
  const river = mill.parts.get("water");
  if (q.get("city") !== "off" && river) {
    const horizon = reachHorizon(river);
    riverBoxes = { near: horizon.near, far: null };
    const card = mill.parts.get("skyline-backdrop");
    if (card) card.visible = false; // before batching, which only merges what is drawn
    cityStatus.state = "loading";
    const from = performance.now();
    cityReady = loadCity({ phone, waterY: horizon.waterY })
      .then((c) => {
        city = c;
        view.scene.add(c.group);
        document.getElementById("map-credit")!.hidden = false;
        Object.assign(cityStatus, { state: "ready", ms: Math.round(performance.now() - from), counts: c.counts });
      })
      .catch((e: unknown) => {
        cityStatus.state = "failed";
        horizon.restore();
        riverBoxes = null;
        if (card) card.visible = true;
        report.push(`city: ${e instanceof Error ? e.message : String(e)}`);
        console.warn(e);
      });
  }
  // A check's slow link (?hold=phase2): phase 2 waits, from the moment the first view's files are under way, until
  // W.loading.release() (the early-switch check: a track that isn't ready yet).
  library.holdAfterFirstView = q.get("hold") === "phase2";
  // The held phase 2 holds the areas' light too (release 9, B): an early switch then meets an area not in yet.
  let releasePhase2: (() => void) | null = null;
  const phase2Released = q.get("hold") === "phase2" ? new Promise<void>((ok) => { releasePhase2 = ok; }) : Promise.resolve();
  // Phase 1's data (release 8): the opening track's whole plan at full tier and every area's light, or what failed.
  let markOpening!: (needs: Map<string, number>) => void;
  const openingPlanned = new Promise<Map<string, number>>((ok) => { markOpening = ok; });
  // Behind the opening view (opening/start.mjs) the first view needn't wait for normal maps: that view lends its own.
  const behindOpening = !!(window as unknown as { __millOpening?: { active?: boolean } }).__millOpening?.active;
  let lentTrack: string | null = null;
  const bakeBytes = { done: 0, total: 0 };
  let markData!: () => void;
  const dataReady = new Promise<void>((ok) => { markData = ok; });
  const looks = { library: "off", lighting: "off" };
  const plans = new Map<string, Map<string, number>>(), centres = new Map<string, Vector3>();
  let planner: StreamPlanner | null = null;
  let firstShares: Map<string, number> | null = null;
  let batches: Batches | null = null;
  let baked: BakedLighting | null = null;
  /** The eye's adaptation to the room it is in (eye.ts): the whole-mill bake's room_exposures, or release 11's areas. */
  let eye: Adaptation | null = null;
  /**
   * The room's exposure for the outdoors seen from it. Measured on the IMG_2053 (ground-floor-rest), its windows alone
   * (proof.mjs's "@outdoors" region, the building's inside excluded; 1 Dec, f933d53, a sweep): the luma p50 223.4 (blown),
   * the app's 155.3 at 3, 206.9 at 6, 229.1 at 8; the brights stop at the cap (~245). The other rooms show no window the
   * footage can calibrate (2036's window in our frame isn't the one in the footage), so theirs is estimated: 2053's scaled by the
   * rooms' footage-matched exposures (release 11: the bakes' calibration_scale; release 12: room_exposures' exposure_scale, the
   * same numbers), never below 1.
   */
  // ?outdoorGain=<n>: a calibration sweep's value (proof.mjs --query), never a visitor's.
  const OUTDOOR_GAIN_2053 = Number(new URLSearchParams(location.search).get("outdoorGain")) || 7;
  const outdoorGainOf = (room: string | null): number => {
    const r = eye?.rooms.find((x) => x.id === room);
    if (!eye || !r || r.outdoors) return 1;
    if (r.id === "ground-floor-rest") return OUTDOOR_GAIN_2053;
    // Release 11's areas carry their exposure in their manifest (baked in, so the eye's rooms hold 1 there).
    const scale = (id: string) => (baked?.areas.length === 1 ? eye!.exposureOf(id) : baked?.areas.find((a) => a.id === id)?.manifest.exposure?.calibration_scale) ?? null;
    const own = scale(r.id), ref = scale("ground-floor-rest");
    return own && ref ? Math.max(1, (OUTDOOR_GAIN_2053 * own) / ref) : 1;
  };
  let mirror: Mirror | null = null;
  let retagMirror: (() => number) | null = null;
  let plannedFor = "";
  // Eyes along a track, with their focal length in device pixels (what a texture repeat covers on this screen).
  const fpxOf = (fovDeg: number) => view.renderer.getDrawingBufferSize(new Vector2()).y / (2 * Math.tan((tour.effectiveFov(fovDeg) * Math.PI) / 360));
  const eyesOf = (id: string): Eye[] => Array.from({ length: 5 }, (_, i) => { const p = tour.designedPose(id, i / 4); return { position: p.position.clone(), fpx: fpxOf(p.fov) }; });
  /** The opening frame's eye: the track's designed start pose, seeing only what is inside its frame (the first view waits
   * for that, not for everything round the track: 30 Nov, runners-open's start inside the base waited on the Red Room's
   * and the kapperij's materials through the openings, 30 slots). */
  const startEye = (id: string): Eye => {
    const p = tour.designedPose(id, tracks.find((t) => t.id === id)?.start ?? 0);
    const cam = view.camera.clone();
    cam.position.copy(p.position); cam.quaternion.copy(p.quaternion);
    cam.fov = tour.effectiveFov(p.fov); cam.updateProjectionMatrix(); cam.updateMatrixWorld(true);
    return { position: p.position.clone(), fpx: fpxOf(p.fov), frustum: new Frustum().setFromProjectionMatrix(new Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse)) };
  };
  const centreOf = (eyes: Eye[]) => eyes.reduce((a, e) => a.add(e.position), new Vector3()).divideScalar(eyes.length);
  /** Tracks still to plan, in turn; a track the visitor moves to jumps the queue. */
  const planQueue: string[] = [];
  const planSoon = (id: string) => {
    if (plans.has(id)) return;
    const i = planQueue.indexOf(id);
    if (i > 0) planQueue.splice(i, 1);
    if (i !== 0) planQueue.unshift(id);
  };
  /** A switch waiting for its track's maps (release 8): that track (or, for the free camera, everything) streams first. */
  let switching: { id: string | null; free: boolean } | null = null;
  // After the track on screen: the next and previous in the list, then the interiors the walk went to (the review, release 8).
  const INTERIORS = ["runners-open", "drive-loop", "red-room"];
  const likelyAfter = (id: string) => {
    const i = tracks.findIndex((t) => t.id === id), n = tracks.length;
    return i < 0 ? INTERIORS : [tracks[(i + 1) % n].id, tracks[(i - 1 + n) % n].id, ...INTERIORS];
  };
  const planKeys = (plan: ReadonlyMap<string, number>) => [...plan].filter(([, w]) => w > 0).map(([k]) => k);
  /**
   * What a track needs of each material it sees, texels across (release 8): its plan, made at the designed field of
   * view, times how far its zoom can magnify (the default fov's tangent over the narrowest one's).
   */
  const needsOf = (id: string): Map<string, number> => {
    const plan = plans.get(id), t = tracks.find((x) => x.id === id);
    if (!plan || !t) return new Map();
    const zoom = Math.tan(((t.fovDefault ?? t.fov[1]) * Math.PI) / 360) / Math.tan((t.fov[0] * Math.PI) / 360);
    return new Map(planKeys(plan).map((k) => [k, plan.get(k)! * Math.max(1, zoom)]));
  };
  const reorder = () => {
    plannedFor = tour.track.id;
    const focus = switching?.id ?? tour.track.id;
    const o = streamOrder(focus, plans, centres, likelyAfter(focus));
    library.prioritize(o.order, o.current);
  };
  /**
   * Plans the tracks a slice at a time, in the frame loop after the frame is drawn and only in the time that frame has
   * spare (planSlice: at most 4 ms, none when the frame was already expensive), so the frame rate holds while the page
   * loads: the opening track first (its plan sets the first view), then the others, reordering as each lands.
   */
  let planSlice: ((budgetMs: number) => void) | null = null;
  let openingPlanDone = false;
  const planAll = (onFirst: (plan: Map<string, number>, shares: Map<string, number>) => void, candidates: (plan: Map<string, number>) => string[]) => {
    const first = tour.track.id;
    planQueue.push(first, ...tracks.map((t) => t.id).filter((id) => id !== first && !plans.has(id)));
    let job: { id: string; eyes: Eye[]; g: Generator<void, Map<string, number>, void>; shares?: boolean } | null = null;
    let spent = 0;
    planSlice = (budgetMs: number) => {
      const t = performance.now(), until = t + budgetMs;
      while (performance.now() < until) {
        if (!job) {
          const id = planQueue.shift();
          if (!id) { planSlice = null; timing.planAll = Math.round(spent + performance.now() - t); return; }
          if (plans.has(id)) continue;
          const eyes = eyesOf(id);
          job = { id, eyes, g: planner!.scores(eyes) };
        }
        const r = job.g.next();
        if (r.done) {
          if (job.shares) {
            // The opening track's shares are in: its first view is the materials that need their full tier and fill
            // part of the frame.
            timing.plan = Math.round(performance.now() - t0plan);
            openingPlanDone = true;
            onFirst(plans.get(first)!, r.value);
            job = null;
            continue;
          }
          plans.set(job.id, r.value);
          centres.set(job.id, centreOf(job.eyes));
          const done = job;
          job = null;
          reorder();
          if (done.id === first) job = { id: first, eyes: done.eyes, g: planner!.shares([startEye(first)], candidates(r.value)), shares: true };
        }
      }
      spent += performance.now() - t;
    };
    const t0plan = performance.now();
  };
  let lightingReady: Promise<void> = Promise.resolve();
  if (q.get("materials") !== "off" && mill.source === "glb") {
    const openPair = mill.anchors.get(`runners-${runnerRooms(mill).open}`)?.getWorldPosition(new Vector3()) ?? new Vector3();
    const driveY = mill.anchors.get("drive-floor")?.getWorldPosition(new Vector3()).y ?? 3.7;
    const base = mill.parts.get("base");
    const insideR = base ? new Box3().setFromObject(base).getSize(new Vector3()).x / 2 - 0.25 : 4.2;
    library.apply(mill, { centre: openPair, topY: driveY - 0.2, insideR })
      .then(async () => {
        looks.library = "colours";
        const occluders: Mesh[] = [];
        // Glass hides nothing behind it (mill.glass): the Red Room's materials seen through its panes are in view
        // (release 8: with the panes as occluders they missed the opening plan and popped in after the reveal).
        const glassSet = new Set<Mesh>(mill.glass);
        mill.root.traverse((o) => { const m = o as Mesh; if (m.isMesh && m.visible && !glassSet.has(m)) { if (!m.geometry.boundsTree) ownIndex(m.geometry).computeBoundsTree(); occluders.push(m); } });
        const slots = library.list();
        planner = new StreamPlanner(slots, occluders);
        // Baked light (WP-23): the probe grids and the areas' units (lit copies load when an area is first lit, after
        // batching: a lit area swaps the batches it touches for remainders). ?bake=off for the comparison.
        if (q.get("bake") !== "off") {
          try {
            mill.root.updateMatrixWorld(true);
            if (!mill.root.matrixWorld.equals(new Matrix4())) throw new Error("the mill isn't at the bake's origin");
            const moving = new Set<Object3D>([...rig.movers(), ...swings.nodes()]);
            const onMover = (part: string) => { const n = mill.parts.get(part); return !!n && anchorOf(n, moving, mill.root) !== mill.root; };
            baked = await BakedLighting.load(mill.root, mill.root, view.renderer, tier, onMover);
            if (baked.status.failed.length) report.push(`bake: ${baked.status.failed.join("; ")}`);
            const rooms = baked.areas.length === 1 ? baked.areas[0].manifest.room_exposures : undefined;
            eye = new Adaptation(rooms ? roomsFrom(rooms) : legacyRooms(baked.areas), { boxesIndoors: !!rooms });
          } catch (e) { baked = null; report.push(`bake: ${e instanceof Error ? e.message : String(e)}`); console.warn(e); }
        }
        // One draw per material per rigid group (3e): the planner, picking and the probe keep the hidden originals. The
        // machinery's UV-mapped library materials merge across their moving groups (one skinned draw per material), split
        // by the mirror's own rule (inside the base and below the stage the water doesn't show), which each such batch
        // then carries as userData.reflects.
        const stageAt = mill.anchors.get("stage-floor")?.getWorldPosition(new Vector3()).y ?? 6.8;
        const baseAxis = base ? new Box3().setFromObject(base).getCenter(new Vector3()) : new Vector3();
        const zoneBox = new Box3();
        // The mirror's own interior rule (mirror.ts Mirror.interior: the whole box, release 10), per member.
        const zone = (m: Mesh) => {
          zoneBox.setFromObject(m);
          return Mirror.interior(zoneBox, { centre: baseAxis, radius: insideR + 0.35, boxRadius: insideR - 0.05, topY: stageAt - 0.1 }) ? "in" : "out";
        };
        batches = batchMeshes(mill.root, [...rig.movers(), ...swings.nodes()], {
          skinnable: (mat) => mat.name.startsWith("lib:") && "LIB_UV" in (mat.defines ?? {}),
          zone,
          alone: inCloth, // a sail's cloth settings switch by visibility

        });
        for (const b of batches.meshes) if (b.userData.zone !== undefined) b.userData.reflects = b.userData.zone === "out";
        // The skyline backdrop reflects as a far shore does across rippled water: a thin hazy band (library.ts,
        // uShoreReflect, in the mirror's pass). Release 3 left it out: its sharp card mirrored as a broad dark band.
        timing.draws = batches.after;
        updateThatch = modelThatch(mill);
        // Daylight at the windows in the dusty air (shafts.ts): one draw, after batching (it isn't part of the mill).
        if (q.get("shafts") !== "off") {
          shafts = new LightShafts(mill.parts.get("cap") ?? null);
          view.scene.add(shafts.mesh);
          shafts.setIndoors(bakeIndoorsAt(view.camera.position));
          shafts.snap();
        }
        // The Zaan's reflection (mirror.ts): the water's meshes (or their batch) carry it; the mirror draws the sky and
        // the outside of the mill. ?water=flat for the comparison.
        const water = library.waterMeshes();
        if (water.length && q.get("water") !== "flat") {
          const drawnWater = new Set<Mesh>([...water, ...water.map((m) => m.userData.batchedInto as Mesh).filter(Boolean)]);
          mirror = new Mirror(water, phone ? 0.25 : 0.5);
          if (riverBoxes) {
            riverBoxes.far = mirror.bounds.clone();
            // The far river reads its reflection along a vertical footprint (library-shader.ts): mipmaps for it.
            Object.assign(mirror.target.texture, { generateMipmaps: true, minFilter: LinearMipmapLinearFilter, anisotropy: 8 });
          }
          sky.mirrorTarget = mirror.target; // the dome takes the white balance into it as the mirror holds it (sky.ts)
          libraryShore.waterY.value = mirror.planeY; // the mirror's camera is below it
          { const h = SKY_STOPS[1][1]; libraryShore.sky.value.set(parseInt(h.slice(1, 3), 16) / 255, parseInt(h.slice(3, 5), 16) / 255, parseInt(h.slice(5, 7), 16) / 255); }
          const stageY = mill.anchors.get("stage-floor")?.getWorldPosition(new Vector3()).y ?? 6.8;
          const axis = base ? new Box3().setFromObject(base).getCenter(new Vector3()) : new Vector3();
          retagMirror = () => Mirror.tag(mill.root, drawnWater, { centre: axis, radius: insideR + 0.35, boxRadius: insideR - 0.05, topY: stageY - 0.1 }, mirror!.planeY);
          retagMirror();
          sky.mesh.layers.enable(REFLECT_LAYER);
        }
        if (greyIn.checked) batches.enable(false);
        // The first view: what the track the page opens on sees, sharper than its preview can show. The previews stream
        // while the tracks are planned; the full tier waits for the opening track's plan.
        const preview = new Map(slots.map((sl) => [sl.key, sl.previewTexels]));
        // The first view waits for the materials the opening track needs sharp and its start frame sees a fair share of
        // (≥ 8% of their sample points in the frame and in sight); the glimpsed ones (a roof through a window) and the rest
        // of the track's sharpen right after.
        planAll(
          // The first view is the opening track's whole plan (release 8): the screen lifts when every map it sees is in,
          // not only its start frame's sharp ones.
          (plan, shares) => {
            firstShares = shares;
            const needs = needsOf(tour.track.id);
            // What the opening frame really shows goes in whole, at its full tier, whatever the plan's sampling saw.
            for (const k of frameSlots(tour.track.id)) if (!needs.has(k)) needs.set(k, Infinity);
            library.setFirstView([...needs.keys()], needs, behindOpening);
            if (behindOpening) lentTrack = tour.track.id;
            markOpening(needs);
          },
          (plan) => firstViewSlots(plan, (k) => preview.get(k) ?? 0),
        );
        const all = library.start();
        // Phase 1: the light of the areas the opening track can light (release 9, B: only those; release 8 loaded every
        // area's here, so the first step inside never waited, and the rest now head phase 2, a switch into one waiting
        // for it), then the opening track's maps.
        if (baked) await baked.prepareSome(areasOf(tour.track.id), (done, total) => { bakeBytes.done = done; bakeBytes.total = total; });
        await library.whenCovered(await openingPlanned, behindOpening ? WITHOUT_NORMALS : undefined);
        markData();
        return all;
      })
      .then(async (all) => { await cityReady; return all; }) // "all in" includes the city (a capture waits for it)
      .then(() => {
        looks.library = library.status.failed.length ? `textures (${library.status.failed.length} failed)` : "textures";
        skies?.rescan(); // the lamps' and windows' materials are the library's by now
        markAllReady();
      })
      .catch((e: unknown) => { looks.library = "failed"; report.push(`materials: ${e instanceof Error ? e.message : String(e)}`); console.warn(e); markData(); });
    {
      const tower = baseBox?.clone();
      if (tower) tower.max.y = 21; // the smock and the cap over the base
      skies = new SkyControl({
        view, filmedSky: sky, root: mill.root, phone, shelter: [...indoorBoxes, ...(tower ? [tower] : [])],
        state: initialSky(q, { sky: store.get("sky"), minutes: store.get("sky-minutes") }), domeScale: riverBoxes ? DOME_WITH_CITY : 1,
        night: () => baked,
      });
      wireSkyPanel(skies);
    }
    lightingReady = applyLighting(view, phone)
      .then((id) => {
        looks.lighting = id;
        if (riverBoxes) {
          sky.level.value.copy(FILMED_SKY_LIGHT);
          sky.mirrorLevel.value.copy(FILMED_SKY_LIGHT).multiplyScalar(FILMED_MIRROR_LIFT);
          sky.grow = DOME_WITH_CITY;
          libraryHaze.color.value.multiply(FILMED_SKY_LIGHT);
          libraryHaze.start.value = FILMED_AIR.start;
          libraryHaze.farFrom.value = FILMED_AIR.farFrom;
          libraryHaze.farScale.value = FILMED_AIR.farScale;
        }
        if (view.renderer.shadowMap.enabled) shadowsOn(mill.root);
        // The sky as filmed (sky.ts): the photo's gradient instead of the HDRI's backdrop, which stays the light.
        if (q.get("sky") !== "hdri") {
          view.scene.background = null;
          view.scene.add(sky.mesh);
          if (view.scene.fog) (view.scene.fog as { color: { set(c: string): void } }).color.set(SKY_STOPS[1][1]);
          skies?.ready();
        }
      })
      .catch((e: unknown) => { looks.lighting = "failed"; report.push(`lighting: ${e instanceof Error ? e.message : String(e)}`); console.warn(e); });
  } else markData();
  void reveal();

  /** The loading screen's bar while phase 1's data comes in: the opening track's maps and every area's light, in bytes. */
  function tickLoad(): void {
    const tex = library.firstViewProgress();
    const done = tex.done + bakeBytes.done, total = tex.total + bakeBytes.total;
    loading.value = progress.set("data", done, total);
    showProgress(`Loading the materials and the light…${total ? ` ${megabytes(done, total)}` : ""}`, loading.value);
  }

  /**
   * The materials a track's start frame shows (release 8's safety net under the plan, which samples a few points per mesh
   * and missed what a window or a doorway shows): rays on a 96 x 54 grid through the designed start frame, 15% wider,
   * through glass (a pane's own material counts, and the ray goes on).
   */
  function frameSlots(id: string): Set<string> {
    const keyOf = new Map<Object3D, string>();
    for (const sl of library.list()) for (const m of sl.meshes) keyOf.set(m, sl.key);
    const targets = [...new Set<Mesh>([...mill.solids, ...([...keyOf.keys()] as Mesh[])])];
    for (const m of targets) if (!m.geometry.boundsTree) ownIndex(m.geometry).computeBoundsTree();
    const glass = new Set<Object3D>(mill.glass);
    const t = trackList.find((x) => x.id === id);
    const p = tour.designedPose(id, t?.start ?? 0);
    const cam = view.camera.clone();
    cam.position.copy(p.position);
    cam.quaternion.copy(p.quaternion);
    cam.fov = Math.min(170, tour.effectiveFov(p.fov) * 1.15);
    cam.updateProjectionMatrix();
    cam.updateMatrixWorld(true);
    const ray = new Raycaster();
    ray.layers.enableAll(); // batched originals sit on a hidden layer (batch.ts): they carry the slots' materials
    (ray as Raycaster & { firstHitOnly: boolean }).firstHitOnly = true;
    const out = new Set<string>(), ndc = new Vector2();
    for (let j = 0; j < 54; j++) for (let i = 0; i < 96; i++) {
      ndc.set(((i + 0.5) / 96) * 2 - 1, ((j + 0.5) / 54) * 2 - 1);
      ray.setFromCamera(ndc, cam);
      ray.far = 2000;
      for (let k = 0; k < 4; k++) {
        const h = ray.intersectObjects(targets, false)[0];
        if (!h) break;
        const key = keyOf.get(h.object);
        if (key) out.add(key);
        if (!glass.has(h.object)) break;
        ray.ray.origin.copy(h.point).addScaledVector(ray.ray.direction, 0.002); // on through the pane
      }
    }
    return out;
  }

  /** Lights the area a view is about, now, if its light is in (the warm pass never fetches an area: release 9, B). */
  async function lightFor(cam: PerspectiveCamera): Promise<void> {
    if (!baked) return;
    const fwd = cam.getWorldDirection(new Vector3()), hit = probe.hit(cam.position, fwd, 30, true);
    const a = baked.areaFor(cam.position, cam.position.clone().addScaledVector(fwd, Number.isFinite(hit) ? hit : 30), bakeIndoorsAt(cam.position));
    // The eye is adapted to the view's room at once (a cut, not a walk), and the windows with it.
    if (eye) {
      const inside = bakeIndoorsAt(cam.position);
      eye.update(cam.position, inside, true);
      eye.snap();
      if (outdoor.auto) outdoor.apply(inside ? outdoorGainOf(eye.room?.id ?? null) : 1);
    }
    if (a && !baked.isPrepared(a.id)) return;
    await baked.lightArea(a?.id ?? null);
  }

  /**
   * The bake areas a track can light (release 9, B), as update() picks them: where the eye stands at 33 points along it
   * (areaFor no longer goes by where it looks). A ready track never waits on an area while it rides. One area (the
   * whole-mill bake) lights every track: asking raycasts over a second, which froze the picture right after the reveal
   * and, behind the opening view, at its hand-over.
   */
  const areasOfTrack = new Map<string, Set<string>>();
  function areasOf(id: string): Set<string> {
    const known = areasOfTrack.get(id);
    if (known || !baked) return known ?? new Set();
    const out = new Set<string>();
    if (baked.areas.length === 1) out.add(baked.areas[0].id);
    else for (let k = 0; k <= 32; k++) {
      const eye = tour.designedPose(id, k / 32).position;
      const a = baked.areaFor(eye, undefined, bakeIndoorsAt(eye));
      if (a) out.add(a.id);
    }
    areasOfTrack.set(id, out);
    return out;
  }

  /** Phase 2's head (release 9, B): every other area's light, the likely tracks' first, then the rest. */
  async function prepareRest(): Promise<void> {
    if (!baked) return;
    await phase2Released;
    // All at once (each is a lightmap and a GLB: one after another, latency left the link idle and every map came in
    // 3 s later than with them in phase 1), the likely tracks' first in the request order.
    const order = [tour.track.id, ...likelyAfter(tour.track.id), ...trackList.map((t) => t.id)].flatMap((id) => [...areasOf(id)]);
    await Promise.all([...new Set([...order, ...baked.areas.map((a) => a.id)])].map((id) => baked!.prepareSome([id])));
    markAllReady();
  }

  /**
   * The hidden warm pass (release 8), behind the loading screen: every material compiled (compile walks hidden objects
   * too, so every area's lit copies), then each track's start view drawn once with its area lit, which compiles the
   * shadow and mirror passes and uploads what that view shows. A track switch afterwards compiles nothing.
   */
  async function warmViews(step: (done: number, total: number) => void): Promise<void> {
    const r = view.renderer, cam = view.camera.clone();
    const total = trackList.length + 1;
    step(0, total);
    await r.compileAsync(view.scene, view.camera);
    // The water's reflection draws into its own target, where three uses no tone mapping and the target's colour space:
    // another variant of every material it may show (release 8: two stage-exterior lit copies compiled on the first
    // move along the water track). compile() runs as compileAsync is called, with the mirror's target and camera bound.
    if (mirror) {
      const before = r.getRenderTarget();
      r.setRenderTarget(mirror.target);
      const reflected = r.compileAsync(view.scene, mirror.camera);
      r.setRenderTarget(before);
      await reflected;
    }
    step(1, total);
    for (const [i, t] of trackList.entries()) {
      const p = tour.designedPose(t.id, t.start);
      cam.position.copy(p.position);
      cam.quaternion.copy(p.quaternion);
      cam.fov = tour.effectiveFov(p.fov);
      cam.aspect = view.camera.aspect;
      cam.updateProjectionMatrix();
      cam.updateMatrixWorld(true);
      await lightFor(cam);
      if (mirror?.wanted(cam)) mirror.render(r, view.scene, cam);
      r.render(view.scene, cam);
      step(i + 2, total);
      await new Promise((ok) => requestAnimationFrame(ok)); // the bar repaints between views
    }
    await lightFor(view.camera);
  }

  /** Phase 1 done: the data, the light, then the warm pass; the screen lifts on a finished view. */
  async function reveal(): Promise<void> {
    try {
      await Promise.all([dataReady, lightingReady]);
      loading.phase = "warm";
      const t = performance.now();
      await warmViews((d, n) => { loading.value = progress.set("warm", d, n); showProgress(`Preparing the mill… view ${d} of ${n}`, loading.value); });
      loading.warmMs = Math.round(performance.now() - t);
      // The room's exposure and the light shafts ease to the opening view's (0.25 s) before it shows.
      for (let i = 0; i < 24; i++) await new Promise((ok) => requestAnimationFrame(ok));
    } catch (e) {
      report.push(`loading: ${e instanceof Error ? e.message : String(e)}`);
      console.warn(e);
    }
    library.settle();
    library.instant = false;
    tour.idle = 0;
    // What the visitor first sees, recorded at this moment (the checks): its track ready, nothing easing in.
    loading.atReveal = { track: tour.track.id, ready: trackReady(tour.track.id), fading: library.fadingCount(), programs: view.renderer.info.programs?.length ?? 0 };
    $("loading").classList.add("done");
    loading.phase = "ready";
    loading.revealedAt = performance.now();
    loading.value = 1;
    window.dispatchEvent(new CustomEvent("mill-refined",{ detail:{view,rig,tour} }));
    for (const f of revealHooks) f();
    void prepareRest();
  }

  // ── Switching to a track whose maps are still coming (release 8) ─────────────────────────────────
  const libraryOn = q.get("materials") !== "off" && mill.source === "glb";
  const switchEl = $("switch-load"), switchLine = $("switch-line"), switchFill = $("switch-fill");
  /** Every map its plan sees is in (no library, or a failed one: every track is, as it was). */
  function trackReady(id: string): boolean {
    if (baked && [...areasOf(id)].some((a) => !baked!.isPrepared(a))) return false;
    if (!libraryOn || looks.library === "failed") return true;
    // Not planned yet: ready once every map is in (a switch to it plans it first, in big slices behind the panel).
    if (!plans.has(id)) return allReady();
    return library.covers(needsOf(id), id === lentTrack ? WITHOUT_NORMALS : undefined);
  }
  const allReady = () => (!libraryOn || looks.library === "failed" || library.status.phase === "done") && (!baked || (baked.prepared && baked.night !== "loading"));
  /** When every map and every area's light are in (the perf gate's "every map"). */
  function markAllReady(): void { if (loading.allReadyAt === null && allReady()) loading.allReadyAt = performance.now(); }
  /**
   * Every switch the visitor makes (the list, next and previous, a hotspot): at once to a ready track; otherwise the
   * view dims under "Loading <track>…" while that track's maps jump the queue, and the move follows when they're in.
   * Another pick replaces the wait; picking the track on screen cancels it.
   */
  function go(id: string): void {
    if (dock.open) {
      // A track from the list: the mill closes at once and the camera goes there.
      const mode = camera.mode;
      dropExplode();
      if (mode === "explode") camera.setMode("tour", { trackId: tour.track.id, instant: true });
    }
    if (trackReady(id) || id === tour.track.id) {
      switching = null;
      switchEl.hidden = true;
      if (camera.mode === "free") leaveFree(id);
      else if (camera.mode === "overview") leaveOverview(id);
      else tour.setTrack(id);
      reorder();
      return;
    }
    if (camera.mode === "free") leaveFree();
    switching = { id, free: false };
    // Its areas' light jumps the queue too (release 9, B): prepare() shares a load already under way.
    if (baked) void phase2Released.then(() => baked!.prepareSome(areasOf(id))).then(markAllReady);
    planSoon(id);
    if (plans.has(id)) reorder();
    tickSwitch();
  }
  function goStep(step: number): void {
    const i = trackList.findIndex((t) => t.id === (switching?.id ?? tour.track.id)), n = trackList.length;
    go(trackList[(((i + step) % n) + n) % n].id);
  }
  /** The free camera goes anywhere: it waits for every map. */
  function requestFree(): void {
    if (allReady()) { switching = null; switchEl.hidden = true; enterFree(); return; }
    freeIn.checked = false;
    switching = { id: null, free: true };
    tickSwitch();
  }
  /** Each frame while a switch waits: its progress, and the move once its maps are in. */
  function tickSwitch(): void {
    const s = switching;
    if (!s) return;
    if (s.free ? allReady() : trackReady(s.id!)) {
      switching = null;
      switchEl.hidden = true;
      if (s.free) enterFree();
      else if (camera.mode === "overview") leaveOverview(s.id!);
      else tour.setTrack(s.id!);
      reorder();
      return;
    }
    const plan = s.id ? plans.get(s.id) : null;
    const keys = s.free ? library.list().map((x) => x.key) : plan ? planKeys(plan) : null;
    const maps = keys ? library.progress(keys) : null;
    // With its areas' light (release 9, B): each area's bytes, in once it's prepared.
    const areas = baked ? (s.free ? baked.areas.map((a) => a.id) : [...areasOf(s.id!)]) : [];
    const light = areas.map((id) => baked!.areas.find((a) => a.id === id)).filter((a): a is NonNullable<typeof a> => !!a)
      .reduce((acc, a) => ({ done: acc.done + (baked!.isPrepared(a.id) ? a.bytes : 0), total: acc.total + a.bytes }), { done: 0, total: 0 });
    const pr = maps || light.total ? { done: (maps?.done ?? 0) + light.done, total: (maps?.total ?? 0) + light.total } : null;
    const t = s.id ? trackList.find((x) => x.id === s.id) : null;
    const name = t ? trackTitle(t, lang) : lang === "nl" ? "de hele molen" : "the whole mill";
    const bytes = pr && pr.total ? ` ${megabytes(pr.done, pr.total)}` : "";
    switchLine.textContent = lang === "nl" ? `${name[0].toUpperCase()}${name.slice(1)} wordt geladen…${bytes}` : `Loading ${name}…${bytes}`;
    switchFill.style.width = pr && pr.total ? `${((100 * pr.done) / pr.total).toFixed(1)}%` : "0%";
    switchEl.hidden = false;
  }
  const greyIn = $<HTMLInputElement>("grey-in");
  // Baked light off first (it puts the batches back), then the batches off: the grey comparison draws the originals.
  greyIn.addEventListener("change", () => { library.grey(greyIn.checked); baked?.enable(!greyIn.checked); batches?.enable(!greyIn.checked); });

  // For the checks (tools/check.mjs) and for the review's eye in the console.
  Object.assign(window, {
    __windmill: {
      mill, rig, tour, free, camera, tracks, view, stats, report, timing, city: cityStatus,
      /** The chosen sky (look only, never the wind): get(), set(), numbers(). docs/sky-api.md. */
      sky: {
        get: () => skies && { lamps: baked?.night ?? "none", sky: skies.state.sky, date: skies.clock().date, time: clockText(skies.clock().minutes), toward: skies.state.toward ?? null, mix: skies.state.mix ?? 0 },
        set: (p: { sky?: SkyChoice; time?: string; date?: string; toward?: SkyWeather | null; mix?: number }) => chooseSky(p),
        numbers: () => skies?.look && { sun: skies.look.sun, moon: skies.look.moon, night: skies.look.night, weather: skies.look.weather, horizon: skies.look.horizon, bakeTint: skies.look.bakeTint },
      }, water: libraryMirror, outdoor, skyMask: sky.mask, wind: libraryWind, haze: libraryHaze, shore: libraryShore, detail: libraryDetail,
      /** The stage gate: whether the model has one, whether its rule runs (zones for these bytes), and its state. */
      gate: { present: gateHere.length > 0, ids: gateHere, ruled: () => gateHere.every((id) => gates.has(id)),
        state: () => Object.fromEntries([...gates].map(([id, g]) => [id, { open: g.open, swing: g.swing, phase: g.phase, zones: g.zones.zones }])) },
      /** Re-read the stage gate's fences from the model (a check that adds a stand-in gate). */
      refreshFences: () => { tour.setFences(fencesNow()); return tour.allowedStretches(tour.runtimes.get("stage-ring")!).length; },
      cloth: { showing: () => sailCloth.showing(), missing: () => sailCloth.missing(), present: () => sailCloth.present, set: (c: Cloth[]) => sailCloth.apply(c) },
      /** Every map's filtering, for a check's sweep (`.value`): anisotropy, and mipmaps (1) or not (0). */
      texFilter: (() => {
        let aniso = 4, mips = 1;
        return {
          maxAniso: view.renderer.capabilities.getMaxAnisotropy(),
          bias: libraryMipBias,
          aniso: { get value() { return aniso; }, set value(v: number) { aniso = v; library.setFiltering({ anisotropy: v }); } },
          mips: { get value() { return mips; }, set value(v: number) { mips = v; library.setFiltering({ mipmaps: v > 0 }); } },
        };
      })(),
      /** The first of the parts' own meshes along a ray (all the model draws, through its originals: not only the
       * probe's solids), its part, and whether that part is the environment (all env-* materials): the app check's guard
       * on the windows' gain. */
      drawnHit: (() => {
        let targets: Mesh[] | null = null;
        const partOf = new Map<Object3D, string>(), env = new Map<string, boolean>();
        const ray = new Raycaster();
        ray.layers.enableAll();
        (ray as Raycaster & { firstHitOnly: boolean }).firstHitOnly = true;
        return (p: Vector3, dir: Vector3, far: number) => {
          if (!targets) {
            targets = [];
            // Glass is seen through (mill.glass): a pane's pixel is mostly what lies behind it, and so is its gain.
            const glass = new Set(mill.glass);
            for (const node of mill.parts.values()) node.traverse((o) => {
              const m = o as Mesh;
              if (!m.isMesh || m.userData.batch || partOf.has(m) || glass.has(m)) return;
              if (!m.geometry.boundsTree) (ownIndex(m.geometry) as unknown as { computeBoundsTree(): void }).computeBoundsTree();
              targets!.push(m);
            });
            // Each mesh's nearest part (a part can hold parts).
            const ids = new Map([...mill.parts].map(([id, n]) => [n as Object3D, id]));
            for (const m of targets) { for (let x: Object3D | null = m; x; x = x.parent) if (ids.has(x)) { partOf.set(m, ids.get(x)!); break; } }
            for (const m of targets) {
              const id = partOf.get(m)!, isEnv = ((m.material as { name?: string }).name ?? "").startsWith("lib:env-");
              env.set(id, (env.get(id) ?? true) && isEnv);
            }
          }
          ray.set(p, dir); ray.near = 0; ray.far = far;
          const h = ray.intersectObjects(targets, false)[0];
          if (!h) return null;
          const part = partOf.get(h.object) ?? "?";
          return { distance: h.distance, part, env: env.get(part) === true };
        };
      })(),
      setTrack: (id: string, instant = true) => tour.setTrack(id, { instant }),
      blocked, probe, library, looks, libraryDebug, sim: () => sim, simWhy: () => simWhy, swings, highlighter, batches: () => batches,
      firstShares: () => (firstShares ? Object.fromEntries(firstShares) : null),
      /** Release 8: phase ("model", "data", "warm", "ready"), when the screen lifted and when every map was in, the warm
       * pass's length; release() lets a held phase 2 (?hold=phase2) go on; go/ready/switching as the visitor's switches see them. */
      loading: Object.assign(loading, {
        release: () => { library.pause(false); releasePhase2?.(); },
        /** The bake areas a track can light (release 9, B: a switch waits for them; the early-switch proof reads it). */
        areas: (id: string) => [...areasOf(id)],
        ready: (id: string) => trackReady(id),
        allReady: () => allReady(),
        go: (id: string) => go(id),
        switching: () => (switching ? { ...switching } : null),
      }),
      dust: () => dustCloud,
      charges,
      tubCharge,
      feed: () => feed,
      sound,
      bakeTint: libraryBakeTint,
      /** The eye's white balance (white-balance.ts): one colour on everything drawn. A check holds the eye to set it. */
      whiteBalance,
      /** The eye's adaptation (eye.ts): its rooms, the room it is in, roomAt for a point. */
      eye: () => eye,
      /** A float render target (tools/walk-light.mjs reads the light and positions back exactly). */
      floatTarget: (w: number, h: number) => new WebGLRenderTarget(w, h, { type: FloatType }),
      mirror: () => mirror,
      /**
       * Hold the camera at a solved pose from the footage (blender/camera_match.py's convention: Blender world, Z up;
       * yaw = compass bearing of the optical axis, 0 = +Y; pitch up +; roll clockwise +), with the vertical field of view
       * of a lens of f mm on a 36 mm-wide sensor for a frame of the given aspect; null lets go.
       */
      holdCamera: (c: { pos: [number, number, number]; ypr: [number, number, number]; f_mm: number; aspect: number } | null) => {
        if (!c) { camHold = null; return; }
        const [yaw, pitch, roll] = c.ypr.map((d) => (d * Math.PI) / 180);
        const fwdB = new Vector3(Math.sin(yaw) * Math.cos(pitch), Math.cos(yaw) * Math.cos(pitch), Math.sin(pitch));
        const toG = (v: Vector3) => new Vector3(v.x, v.z, -v.y); // Blender (Z up) → glTF (Y up)
        const fwd = toG(fwdB).normalize();
        const right0 = new Vector3().crossVectors(fwd, new Vector3(0, 1, 0)).normalize();
        const up0 = new Vector3().crossVectors(right0, fwd);
        const right = right0.clone().multiplyScalar(Math.cos(roll)).addScaledVector(up0, Math.sin(roll));
        const up = up0.clone().multiplyScalar(Math.cos(roll)).addScaledVector(right0, -Math.sin(roll));
        const m = new Matrix4().makeBasis(right, up, fwd.clone().negate());
        const fovV = (2 * Math.atan(36 / c.aspect / 2 / c.f_mm) * 180) / Math.PI;
        camHold = { position: toG(new Vector3(...c.pos)), quaternion: new Quaternion().setFromRotationMatrix(m), fov: fovV };
      },
      /** A runner's compass bearing round its spindle (Blender convention, as the solves give it), degrees; by default the
       * open chalk pair's outer runner (pairs.room). */
      runnerBearing: (id = `runner-${openSide}-2`, spindle = `spindle-${openSide}`) => {
        const r = mill.parts.get(id)?.getWorldPosition(new Vector3()), s = mill.parts.get(spindle)?.getWorldPosition(new Vector3());
        if (!r || !s) return null;
        return ((Math.atan2(r.x - s.x, -(r.z - s.z)) * 180) / Math.PI + 360) % 360;
      },
      /** Hold the machine still (or let it run again): the checks' taps want a part to stay under the finger. */
      freeze: (on: boolean) => { frozen = on; },
      /** Contract parts with geometry that draw nothing (the app check fails on any). */
      // The photo skyline card is hidden on purpose while the city loads or stands in for it (?city=off and a failed city keep it).
      undrawn: () => undrawnParts(mill.parts, baked ? (m) => baked!.standsIn(m) : undefined).filter((id) => !(id === "skyline-backdrop" && (cityStatus.state === "ready" || cityStatus.state === "loading"))),
      baked: () => baked,
      /** The exploded view: `set(a)`, 0..1, drawn from the next frame (no easing of its own); 0 is the mill as it was. */
      explode: { set: (a: number) => exploder.set(a), get: () => exploder.get(), get stats() { return exploder.stats; } },
      /** The visible set (visible.ts): what tools/visible-set.mjs measures and proves, and what the app hides. */
      visible: {
        interior: () => { const sh = shellOf(mill.parts.get("base"), mill.anchors.get("stage-floor")?.getWorldPosition(new Vector3()).y ?? 6.8); return sh ? interiorDrawables(view.scene, sh) : []; },
        shell: () => shellOf(mill.parts.get("base"), mill.anchors.get("stage-floor")?.getWorldPosition(new Vector3()).y ?? 6.8),
        sig: (o: Object3D) => sigOf(o),
        use: (d: VisibleData | null) => { visibleSet = d ? new VisibleSet(d) : null; },
        get loaded() { return visibleSet !== null; },
        set enabled(on: boolean) { if (visibleSet) visibleSet.enabled = on; },
        get enabled() { return visibleSet?.enabled ?? false; },
      },
      /** Inside the base below the stage, or a shed: the baked light's indoors rule (the app check's room test reads it). */
      indoorsAt: (p: Vector3) => indoorsAt(p),
      /** The baked light's indoors test (enclosed by walls), which picks the lit area with the eye. */
      bakeIndoorsAt: (p: Vector3) => bakeIndoorsAt(p),
      enclosedAt: (p: Vector3) => enclosedAt(p),
      /** Each moving node's angle from rest about its local +Y (radians): the shafts and the runners' rolls. */
      readAngles: () => rig.readAngles(),
      /** The stream plans: per track, the texels each material needs (tools/loading.mjs reads them). */
      plans: () => Object.fromEntries([...plans].map(([id, p]) => [id, Object.fromEntries(p)])),
      /** A flat, unlit, untoned material (tools/colour.mjs masks a material's meshes with it). */
      makeFlat: (color: number) => new MeshBasicMaterial({ color, toneMapped: false, fog: false, side: DoubleSide }),
      clearance: (p: Vector3, max = 3) => probe.clearance(p, max),
      nearRoom,
      /** Clearance at the worst phase of the machine's motion (the check's measure). */
      phasedClearance: (p: Vector3, max = 3) => phasedClearance(rig, probe, p, max, PHASES),
      setScheme, enterFree, leaveFree, setLang, card, caption, pick: (x: number, y: number) => pickPart(mill, view.camera, canvas, x, y),
      labelOf: (id: string) => ({ nl: parts[id]?.nl, en: parts[id]?.en }),
      /** The clash gate: hold the machine in a state (sail and cap degrees, chisel heights, lever swings). */
      pose: (st: { sailDeg: number; capYawDeg: number; chisels?: Record<string, number>; swings?: Record<string, number>; rolls?: Record<string, number>; gates?: Record<string, number> }) => {
        frozen = true;
        // The stage gates as open as a frame shows them (degrees from closed: the outline pass, a label's swingDeg), held
        // there; a pose without them lets the gates' own rule run again.
        heldGates.clear();
        for (const [id, deg] of Object.entries(st.gates ?? {})) { const open = gateOpenDegOf(mill.parts.get(id)); if (Number.isFinite(open)) { heldGates.add(id); swings.setDeg(id, Math.sign(open || 1) * deg); } }
        const d = rig.drive;
        d.setTargetRpm(0);
        d.sailRate = 0;
        d.sailAngle = (st.sailDeg * Math.PI) / 180;
        d.capYaw = d.targetCapYaw = d.capRestYaw + (st.capYawDeg * Math.PI) / 180;
        const cam = d.shaftAngle("camshaft");
        for (const c of d.chisels) d.chiselState.get(c.id)!.height = st.chisels?.[c.id] ?? camLiftOf(c, cam);
        rig.apply();
        // A runner's roll as measured in the footage (degrees from rest), where the kinematic one isn't it.
        for (const [id, deg] of Object.entries(st.rolls ?? {})) rig.setRunnerRoll(id, (deg * Math.PI) / 180);
        for (const id of ["brake-lever", "wervelbalk-n", "wervelbalk-s"]) swings.setDeg(id, st.swings?.[id] ?? 0);
        mill.root.updateMatrixWorld(true);
      },
      /** The clash gate: two parts lit (orange, blue), a marker at a point, the camera looking at it from open space. */
      showClash: (a: string, b: string, at: [number, number, number]) => {
        hiA.set([mill.parts.get(a)!].filter(Boolean), 0.6);
        hiB.set([mill.parts.get(b)!].filter(Boolean), 0.6);
        const p = new Vector3(...at);
        marker.position.copy(p);
        marker.visible = true;
        // Back off towards the most open direction, as far as 1.2 m.
        let best = { d: new Vector3(0, 0, 1), room: -1 };
        for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) {
          if (!x && !y && !z) continue;
          const d = new Vector3(x, y * 0.7, z).normalize();
          const hit = probe.hit(p.clone().addScaledVector(d, 0.05), d, 1.2);
          const room = Number.isFinite(hit) ? hit : 1.2;
          if (room > best.room) best = { d, room };
        }
        const eye = p.clone().addScaledVector(best.d, Math.max(0.25, Math.min(1.2, best.room) - 0.08));
        enterFree();
        free.position.copy(eye);
        const look = p.clone().sub(eye).normalize();
        free.yaw.set(Math.atan2(-look.x, -look.z));
        free.pitch.set(Math.asin(Math.max(-1, Math.min(1, look.y))));
        free.fov.set(70);
        free.velocity.set(0, 0, 0);
        return { eye: [eye.x, eye.y, eye.z], room: best.room };
      },
      /** A part's centre on screen, CSS px (for the check's taps), or null if behind the camera. */
      screenOf: (id: string) => {
        const n = mill.parts.get(id);
        if (!n) return null;
        const c = new Box3().setFromObject(n).getCenter(new Vector3()).project(view.camera);
        if (c.z > 1) return null;
        const r = canvas.getBoundingClientRect();
        return { x: r.left + ((c.x + 1) / 2) * r.width, y: r.top + ((1 - c.y) / 2) * r.height };
      },
      setHeading: (deg: number) => rig.drive.setHeading(deg),
      yawFor: headingToYaw,
      mode: () => camera.mode,
      overview: {
        enter: enterOverview,
        exit: leaveOverview,
        setShell: setOverviewShell,
        shell: () => overviewStage.shell,
        select: selectOverviewTrack,
        selected: () => overviewStage.selected,
        screenOfTrack: (id: string) => overviewStage.screenOfTrack(id, view.camera, canvas),
        camera: overview,
      },
    },
  });
  // The opening view's moving mill becomes this one's (opening/after-reveal.mjs), so the hand-over has no jump.
  const takeOver = async (shown: { angle: number; rpm: number; headingDeg: number; atMs: number }): Promise<void> => {
    if (sim) await sim.control({ type: "takeover", ...shown });
    else {
      rig.drive.sailAngle = shown.angle + (shown.rpm * Math.PI / 30) * ((Date.now() - shown.atMs) / 1000);
      rig.drive.sailRate = (shown.rpm * Math.PI) / 30;
      rig.apply();
    }
    for (let i = 0; i < 3; i++) await new Promise((ok) => requestAnimationFrame(ok)); // drawn from the new motion
  };
  const lendNormals = (normals: ReadonlyMap<string, Texture>): void => library.lend(normals);
  window.dispatchEvent(new CustomEvent("mill-streaming",{detail:{view,rig,mill,takeOver,lendNormals}}));
}

main().catch((err: unknown) => {
  // On screen: what failed and why (a LoadError names the URL, the status or network error, and the attempt).
  console.error(err);
  const box = document.getElementById("load-error"), retry = document.getElementById("load-retry");
  const line = document.getElementById("load-line");
  if (line) line.textContent = "The mill didn't load.";
  if (box) {
    box.hidden = false;
    box.textContent = err instanceof LoadError ? err.message : `${err instanceof Error ? `${err.name}: ${err.message}` : String(err)} (while starting the app; ${location.href})`;
  }
  if (retry) { retry.hidden = false; retry.addEventListener("click", () => location.reload()); }
  document.getElementById("loading")?.classList.remove("done");
});
