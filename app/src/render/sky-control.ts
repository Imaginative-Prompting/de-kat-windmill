// The sky's choice (release 14): "filmed" leaves the calibrated 30 Nov morning exactly as the lighting preset set it;
// any other choice swaps in the open sky (open-sky.ts) and sets the sun, the image light, the haze, the baked light's
// tint, the city's windows, the lamps and the rain from computeLook (look.ts). Look only: it reads the simulation's wind
// to slant the rain and drift the clouds, and writes nothing back to it.

import { Box3, Color, Vector3 } from "three";
import type { Mesh, Object3D, PerspectiveCamera, Texture } from "three";
import { cityLook } from "./city.ts";
import { libraryHaze, libraryMirror, libraryShore, librarySky, libraryWind } from "./library.ts";
import { computeLook, lightning, liveWeather, mixWeather, SKY_CHOICES, WEATHER } from "./look.ts";
import type { Look, SkyChoice, SkyWeather, Weather } from "./look.ts";
import { OpenSky } from "./open-sky.ts";
import { Rain } from "./rain.ts";
import { REFLECT_LAYER } from "./mirror.ts";
import type { View } from "./scene.ts";
import type { Sky } from "./sky.ts";
import { fromDutch, sunAt, toDutch } from "./sun.ts";

/** The day it was filmed: the date a chosen time of day is on unless ?date= says otherwise. */
export const FILMED_DATE = "2026-11-30";
export const FILMED_MINUTES = 12 * 60 + 20;
/** The night bake's light at full night. Indoors it is the lamps as baked; from outside, in the dark, the camera
 *  exposes longer and the lit rooms read brighter (both set on stills of the lamps-only bake, 8 Dec). */
export const LAMP_GAIN = { indoors: 1, outdoors: 2 };
/** The open sky's image light against its dome: the dome is drawn as a camera sees it, the land wants it stronger. */
const IMAGE_LIGHT = 2.0;
const LIVE_URL = "https://api.open-meteo.com/v1/forecast?latitude=52.475&longitude=4.818&current=weather_code,cloud_cover,precipitation,visibility&timezone=GMT";

/** `toward` and `mix`: part of the way (0..1) from the chosen sky's weather to another (a storm rolling in). */
export interface SkyState { sky: SkyChoice; date: string; minutes: number; toward?: SkyWeather; mix?: number }

export const isWeather = (v: string | null | undefined): v is SkyWeather => !!v && Object.hasOwn(WEATHER, v);

/** Where the clouds are: carried along from the last frame, so a turning wind bends their path; after a clock set back or
 * jumped (a capture's new take) they are where that clock puts them, the same every time. */
export function drifted(was: { x: number; y: number }, dir: { x: number; y: number }, from: number, to: number): { x: number; y: number } {
  const step = to - from, jumped = step < 0 || step > 2;
  const k = (jumped ? to : step) * 0.0016, base = jumped ? { x: 0, y: 0 } : was;
  return { x: (base.x - dir.x * k) % 64, y: (base.y - dir.y * k) % 64 };
}

/** "07:45" → 465; anything else → null. */
export function parseClock(text: string | null | undefined): number | null {
  const m = /^(\d{1,2}):(\d{2})$/.exec(text ?? "");
  if (!m) return null;
  const h = Number(m[1]), min = Number(m[2]);
  return h < 24 && min < 60 ? h * 60 + min : null;
}

export const clockText = (minutes: number): string =>
  `${String(Math.floor(minutes / 60)).padStart(2, "0")}:${String(Math.floor(minutes % 60)).padStart(2, "0")}`;

export type PresetTime = "sunrise" | "noon" | "golden" | "night";

/** The panel's named times on a date (minutes at the mill): the sun just up, at its highest, low in the afternoon
 * (5° up and falling), and nine at night. */
export function presetMinutes(date: string): Record<PresetTime, number> {
  const up = (m: number) => sunAt(fromDutch(date, m)).elevation;
  let noon = 720, sunrise = 480, golden = 960;
  for (let m = 600; m <= 900; m += 5) if (up(m) > up(noon)) noon = m;
  for (let m = 180; m < noon; m += 5) if (up(m) >= 1.5) { sunrise = m; break; }
  for (let m = noon; m <= 1380; m += 5) if (up(m) >= 5) golden = m;
  return { sunrise, noon, golden: Math.max(noon, golden), night: 21 * 60 };
}

/** The starting state from the page's address, then what the visitor last chose. */
export function initialSky(q: URLSearchParams, stored: { sky?: string | null; minutes?: string | null }): SkyState {
  const choice = (v: string | null | undefined) => SKY_CHOICES.find((c) => c === v);
  const asked = choice(q.get("sky"));
  const time = parseClock(q.get("time")), date = /^\d{4}-\d{2}-\d{2}$/.test(q.get("date") ?? "") ? q.get("date")! : null;
  const sky = asked ?? choice(stored.sky) ?? "filmed";
  const minutes = (asked ? time : null) ?? (stored.minutes ? Number(stored.minutes) : null) ?? FILMED_MINUTES;
  const state: SkyState = { sky, date: (asked && date) || FILMED_DATE, minutes: Number.isFinite(minutes) ? Math.min(1439, Math.max(0, minutes)) : FILMED_MINUTES };
  const toward = q.get("toward"), mix = Number(q.get("mix") ?? 0);
  if (asked && asked !== "filmed" && isWeather(toward)) Object.assign(state, { toward, mix: Number.isFinite(mix) ? Math.min(1, Math.max(0, mix)) : 0 });
  return state;
}

interface Filmed {
  environment: Texture | null; environmentIntensity: number; hemi: number; hemiSky: Color; hemiGround: Color; exposure: number;
  peat: Vector3;
  sunColor: Color; sunIntensity: number; sunPosition: Vector3; sunVisible: boolean;
  haze: { density: number; color: Vector3; start: number; farFrom: number; farScale: number };
  shore: Vector3;
}

interface Glass { mesh: Mesh; kind: "window" | "lamp" }

/** The night bake (baked.ts): asked for at night, then lit as far as the lamps are up. */
export interface NightLight { readonly night: string; wantNight(): void; nightGain(amount: number): void }

export class SkyControl {
  readonly open: OpenSky;
  readonly rain: Rain;
  readonly state: SkyState;
  /** The numbers in force (null while "filmed"): for checks. */
  look: Look | null = null;
  /** Live weather as last read, and where it came from. */
  live: { weather: Weather; at: number } | null = null;
  private readonly view: View;
  private readonly filmedSky: Sky;
  private readonly root: Object3D;
  private filmed: Filmed | null = null;
  private glass: Glass[] = [];
  private indoors = false;
  private lampGain = LAMP_GAIN.outdoors;
  private refreshed = 0;
  private blown = 0;
  private readonly bake: () => NightLight | null;

  constructor(opts: { view: View; filmedSky: Sky; root: Object3D; phone: boolean; state: SkyState; shelter: Box3[]; domeScale: number; night?: () => NightLight | null }) {
    this.bake = opts.night ?? (() => null);
    this.view = opts.view;
    this.filmedSky = opts.filmedSky;
    this.root = opts.root;
    this.state = opts.state;
    this.open = new OpenSky(opts.filmedSky.gain);
    this.open.grow = opts.domeScale;
    this.open.mesh.layers.enable(REFLECT_LAYER);
    this.rain = new Rain(opts.phone ? 2400 : 6000);
    this.rain.shelter(opts.shelter);
    opts.view.scene.add(this.open.mesh, this.rain.mesh);
  }

  /** Once the lighting preset is in: remember it (it is "filmed"), then apply the choice. */
  ready(): void {
    const { scene, sun, hemi } = this.view;
    this.filmed = {
      environment: scene.environment, environmentIntensity: scene.environmentIntensity, hemi: hemi.intensity,
      hemiSky: hemi.color.clone(), hemiGround: hemi.groundColor.clone(), exposure: this.view.renderer.toneMappingExposure,
      sunColor: sun.color.clone(), sunIntensity: sun.intensity, sunPosition: sun.position.clone(), sunVisible: sun.visible,
      haze: { density: libraryHaze.density.value, color: libraryHaze.color.value.clone(), start: libraryHaze.start.value, farFrom: libraryHaze.farFrom.value, farScale: libraryHaze.farScale.value },
      shore: libraryShore.sky.value.clone(), peat: libraryMirror.peat.value.clone(),
    };
    if (this.state.sky !== "filmed") this.apply();
  }

  set(patch: Partial<SkyState>): void {
    Object.assign(this.state, patch);
    this.apply();
  }

  /** The instant the sky stands at. */
  instant(): Date {
    return this.state.sky === "live" ? new Date() : fromDutch(this.state.date, this.state.minutes);
  }

  /** The mill's clock at that instant (for the slider). */
  clock(): { date: string; minutes: number } {
    if (this.state.sky === "live") return toDutch(new Date());
    if (this.state.sky === "filmed") return { date: FILMED_DATE, minutes: FILMED_MINUTES };
    return { date: this.state.date, minutes: this.state.minutes };
  }

  private async readLive(): Promise<void> {
    try {
      const r = await fetch(LIVE_URL, { signal: AbortSignal.timeout(6000) });
      if (!r.ok) return;
      const now = ((await r.json()) as { current?: Record<string, unknown> }).current;
      const n = (k: string, d: number) => (typeof now?.[k] === "number" ? (now[k] as number) : d);
      this.live = { weather: liveWeather({ code: n("weather_code", 3), cloudCover: n("cloud_cover", 90), precipitation: n("precipitation", 0), visibility: n("visibility", 20000) }), at: Date.now() };
      if (this.state.sky === "live") this.apply();
    } catch { /* No weather: an ordinary cloudy sky stands, under the true sun. */ }
  }

  apply(): void {
    const filmed = this.filmed;
    if (!filmed) return; // ready() will
    const { scene, sun, hemi, renderer } = this.view;
    this.refreshed = performance.now();
    if (this.state.sky === "filmed") {
      this.look = null;
      this.open.mesh.visible = false;
      this.filmedSky.mesh.visible = true;
      scene.environment = filmed.environment;
      scene.environmentIntensity = filmed.environmentIntensity;
      hemi.intensity = filmed.hemi;
      hemi.color.copy(filmed.hemiSky);
      hemi.groundColor.copy(filmed.hemiGround);
      renderer.toneMappingExposure = filmed.exposure;
      sun.color.copy(filmed.sunColor);
      sun.intensity = filmed.sunIntensity;
      sun.position.copy(filmed.sunPosition);
      sun.visible = filmed.sunVisible;
      libraryHaze.density.value = filmed.haze.density;
      libraryHaze.color.value.copy(filmed.haze.color);
      libraryHaze.start.value = filmed.haze.start;
      libraryHaze.farFrom.value = filmed.haze.farFrom;
      libraryHaze.farScale.value = filmed.haze.farScale;
      libraryShore.sky.value.copy(filmed.shore);
      libraryMirror.peat.value.copy(filmed.peat);
      librarySky.tint.value.set(1, 1, 1);
      librarySky.tintOut.value.set(1, 1, 1);
      librarySky.sun.value = 0;
      this.bake()?.nightGain(0);
      cityLook.night.value = 0;
      cityLook.wet.value = 0;
      this.rain.set(0, [0, 0, 0]);
      this.lamps();
      return;
    }
    if (this.state.sky === "live" && (!this.live || Date.now() - this.live.at > 10 * 60_000)) {
      if (this.live) this.live.at = Date.now(); // one request at a time
      void this.readLive();
    }
    const chosen = this.state.sky === "live" ? (this.live?.weather ?? WEATHER.cloudy) : WEATHER[this.state.sky];
    const weather = this.state.toward ? mixWeather(chosen, WEATHER[this.state.toward], this.state.mix ?? 0) : chosen;
    const look = computeLook(this.instant(), weather);
    this.look = look;
    this.open.set(look);
    this.open.mesh.visible = true;
    this.filmedSky.mesh.visible = false;
    scene.environment = this.open.environment(renderer);
    scene.environmentIntensity = IMAGE_LIGHT;
    const most = Math.max(...look.fill);
    hemi.intensity = most;
    hemi.color.setRGB(look.fill[0] / (most || 1), look.fill[1] / (most || 1), look.fill[2] / (most || 1));
    hemi.groundColor.copy(hemi.color).multiplyScalar(0.4);
    this.expose();
    const key = look.keyColor, peak = Math.max(key[0], key[1], key[2]);
    sun.visible = peak > 0.002;
    sun.intensity = peak;
    sun.color.setRGB(key[0] / (peak || 1), key[1] / (peak || 1), key[2] / (peak || 1));
    // Never from below: a light on the horizon still rakes the land.
    sun.position.set(look.keyDir[0], Math.max(0.035, look.keyDir[1]), look.keyDir[2]).normalize().multiplyScalar(110);
    libraryHaze.density.value = weather.haze;
    libraryHaze.color.value.set(look.horizon[0], look.horizon[1], look.horizon[2]);
    libraryHaze.start.value = 25;
    libraryHaze.farFrom.value = 0;
    libraryHaze.farScale.value = 1;
    libraryShore.sky.value.set(look.horizon[0], look.horizon[1], look.horizon[2]);
    libraryMirror.peat.value.copy(filmed.peat).multiplyScalar(look.water);
    cityLook.night.value = look.night;
    cityLook.wet.value = Math.min(1, weather.rain * 2);
    // Windows lit: most in the early evening, few in the small hours.
    const m = this.clock().minutes;
    cityLook.lit.value = m >= 16 * 60 && m < 23 * 60 ? 0.42 : m >= 6 * 60 && m < 16 * 60 ? 0.3 : 0.14;
    this.rain.set(weather.rain, [look.horizon[0] + 0.02, look.horizon[1] + 0.022, look.horizon[2] + 0.028]);
    this.tint(1);
    this.lamps();
  }

  /** The camera's exposure for where the eye is. */
  private expose(): void {
    if (this.filmed && this.look) this.view.renderer.toneMappingExposure = this.filmed.exposure * (this.indoors ? this.look.roomEye : this.look.eye);
  }

  /** The baked light's tint and the sun on it, eased towards where the eye is. */
  private tint(k: number, flash = 0): void {
    const look = this.look;
    if (!look) return;
    const bake = this.bake();
    if (look.lamps > 0) bake?.wantNight();
    this.lampGain += ((this.indoors ? LAMP_GAIN.indoors : LAMP_GAIN.outdoors) - this.lampGain) * k;
    bake?.nightGain(look.lamps * this.lampGain);
    const to = this.indoors ? (bake?.night === "in" ? look.roomSky : look.roomTint) : look.bakeTint;
    const boost = 1 + 2.2 * flash;
    const v = librarySky.tint.value, o = librarySky.tintOut.value;
    v.set(v.x + (to[0] * boost - v.x) * k, v.y + (to[1] * boost - v.y) * k, v.z + (to[2] * boost - v.z) * k);
    o.set(look.bakeTint[0] * boost, look.bakeTint[1] * boost, look.bakeTint[2] * boost);
    // The live sun on the baked walls, from outside only: indoors the bake has the light.
    librarySky.sun.value = this.indoors ? 0 : 1;
  }

  /** The lamps' and windows' meshes are not the ones last found (materials swapped, parts batched): look again. */
  rescan(): void {
    this.glass = [];
    this.lamps();
  }

  /** Lamps and lit windows. */
  lamps(): void {
    if (!this.glass.length) {
      this.root.traverse((o) => {
        const mesh = o as Mesh;
        if (!mesh.isMesh) return;
        const name = (Array.isArray(mesh.material) ? mesh.material[0] : mesh.material)?.name ?? "";
        if (/lamp[-/]glass/.test(name)) this.glass.push({ mesh, kind: "lamp" });
        else if (/window-glass/.test(name)) this.glass.push({ mesh, kind: "window" });
      });
    }
    const night = this.look?.night ?? 0;
    for (const { mesh, kind } of this.glass) {
      for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        const m = material as { emissive?: Color; emissiveIntensity?: number; opacity: number; transparent: boolean; userData: Record<string, unknown> };
        if (!m.emissive) continue;
        m.userData.skyEmissive ??= { color: m.emissive.clone(), intensity: m.emissiveIntensity ?? 1, opacity: m.opacity };
        const was = m.userData.skyEmissive as { color: Color; intensity: number; opacity: number };
        // A window glows only to who stands outside it.
        const glow = kind === "lamp" ? 3 * night : this.indoors ? 0 : 1.5 * night;
        if (glow > 0) {
          m.emissive.setRGB(1, 0.55, 0.22);
          m.emissiveIntensity = glow;
        } else {
          m.emissive.copy(was.color);
          m.emissiveIntensity = was.intensity;
        }
        // Clear glass shows a glow only as far as it is solid: a lit window closes up as the light outside goes.
        if (kind === "window" && m.transparent) m.opacity = was.opacity * (this.indoors ? 1 : 1 + 2.5 * night);
      }
    }
  }

  /** Each frame: the dome with the eye, the clouds and rain with the wind, lightning, and the live clock. */
  step(dt: number, camera: PerspectiveCamera, indoors: boolean, cut: boolean): void {
    this.open.follow(camera);
    if (!this.look) return;
    if (indoors !== this.indoors) {
      this.indoors = indoors;
      this.lamps();
      this.expose();
    }
    const time = libraryWind.time.value, dir = libraryWind.dir.value, speed = libraryWind.speed.value;
    const flash = this.look.weather.thunder > 0 ? lightning(time) * this.look.weather.thunder : 0;
    this.open.flash.value = flash;
    const at = drifted(this.open.drift.value, dir, this.blown, time);
    this.blown = time;
    this.open.drift.value.set(at.x, at.y);
    this.tint(cut ? 1 : Math.min(1, dt * 3), flash);
    this.rain.step(time, dir.x * speed, -dir.y * speed);
    if (this.state.sky === "live" && performance.now() - this.refreshed > 60_000) this.apply();
  }
}
