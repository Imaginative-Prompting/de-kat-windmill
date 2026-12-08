// What a time of day and a weather mean for the light (release 14): one pure function from the instant at De Kat and the
// weather to every number the renderer takes. "Filmed, 30 Nov" is not here: that is the calibrated overcast, and nothing
// below touches it. The sky never moves the simulation: the wind is its own choice (main.ts).
// Units are the app's linear radiance, with a camera's exposure already folded in (a clear noon is 1; dimmer skies are
// exposed up, but not all the way: night stays night).

import { SKY_H, SKY_W, sampleTable, skyIrradiance, skyTable, sunThrough } from "./atmosphere.ts";
import { hash01 } from "./city-data.ts";
import type { Rgb } from "./atmosphere.ts";
import { moonAt, sunAt } from "./sun.ts";
import type { Bearing } from "./sun.ts";

export type SkyWeather = "clear" | "cloudy" | "rain" | "fog" | "storm";
export type SkyChoice = "filmed" | "live" | SkyWeather;
export const SKY_CHOICES: readonly SkyChoice[] = ["filmed", "live", "clear", "cloudy", "rain", "fog", "storm"];

export interface Weather {
  /** Share of the sky under cloud, 0..1. */
  cover: number;
  /** How slate the clouds are, 0 fair-weather white .. 1 storm. */
  dark: number;
  /** The air's haze per metre. */
  haze: number;
  /** Rain, 0..1. */
  rain: number;
  /** Lightning, 0..1. */
  thunder: number;
  /** Fog on the dome, 0..1 (the haze above carries it over the land). */
  fog: number;
  /** The light under a full deck against a clear sky's, at the same sun. */
  under: number;
}

export const WEATHER: Record<SkyWeather, Weather> = {
  clear: { cover: 0.16, dark: 0, haze: 0.0001, rain: 0, thunder: 0, fog: 0, under: 0.6 },
  cloudy: { cover: 0.72, dark: 0.2, haze: 0.00018, rain: 0, thunder: 0, fog: 0, under: 0.55 },
  rain: { cover: 0.98, dark: 0.55, haze: 0.00055, rain: 0.6, thunder: 0, fog: 0.15, under: 0.34 },
  fog: { cover: 1, dark: 0.1, haze: 0.011, rain: 0, thunder: 0, fog: 1, under: 0.5 },
  storm: { cover: 1, dark: 1, haze: 0.0007, rain: 1, thunder: 1, fog: 0.1, under: 0.17 },
};

/** Between two weathers, 0..1: a storm rolling in is one number turned up. */
export function mixWeather(from: Weather, to: Weather, t: number): Weather {
  const k = Math.min(1, Math.max(0, t));
  const at = (key: keyof Weather) => from[key] * (1 - k) + to[key] * k; // exact at both ends
  return { cover: at("cover"), dark: at("dark"), haze: at("haze"), rain: at("rain"), thunder: at("thunder"), fog: at("fog"), under: at("under") };
}

/** Open-Meteo's current weather as ours: the WMO code first, the cloud cover and visibility for how much. */
export function liveWeather(now: { code: number; cloudCover: number; precipitation: number; visibility: number }): Weather {
  const cover = Math.min(1, Math.max(0, now.cloudCover / 100));
  const fogged = now.code === 45 || now.code === 48 || now.visibility < 1000;
  if (fogged) return { ...WEATHER.fog, haze: Math.min(0.02, Math.max(0.003, 3 / Math.max(150, now.visibility))) };
  if (now.code >= 95) return WEATHER.storm;
  const wet = (now.code >= 51 && now.code <= 67) || (now.code >= 80 && now.code <= 82);
  if (wet) return { ...WEATHER.rain, rain: Math.min(1, 0.3 + now.precipitation * 0.18) };
  const base = cover < 0.35 ? WEATHER.clear : WEATHER.cloudy;
  const haze = Math.max(base.haze, Math.min(0.002, 3 / Math.max(1500, now.visibility)));
  return { ...base, cover: Math.max(0.05, cover), dark: cover > 0.85 ? 0.35 : base.dark, haze };
}

export interface Look {
  sun: Bearing;
  moon: Bearing & { lit: number };
  /** Towards the sun and the moon in three's frame (x east, y up, z south). */
  sunDir: Rgb;
  moonDir: Rgb;
  /** The light that casts (the sun, or the moon by night): its direction and its colour with its strength in it. */
  keyDir: Rgb;
  keyColor: Rgb;
  /** The light from everywhere that the image light does not give: the sunlit land's bounce by day, the towns' glow on a
   * Dutch night. For what has no baked light (the polder, the city); the baked surfaces carry their own (bakeTint). */
  fill: Rgb;
  /** How far the camera's exposure opens against the filmed one, outdoors and in a room. */
  eye: number;
  roomEye: number;
  /** The river's own colour against the filmed one: lit by a direct sun the peat water turned to mud. */
  water: number;
  /** The clear sky: SKY_W × SKY_H × rgb radiance (atmosphere.ts's layout). */
  table: Float32Array;
  /** The sun's disc and the lit and shaded sides of cloud. */
  discColor: Rgb;
  cloudLit: Rgb;
  cloudShade: Rgb;
  /** A full deck overhead and at the horizon. */
  deckTop: Rgb;
  deckLow: Rgb;
  /** What the night adds to the sky, overhead and the towns' glow low down. */
  nightSky: Rgb;
  glow: Rgb;
  /** The horizon's light: what the haze fades to. */
  horizon: Rgb;
  /** The sky's light on flat ground. */
  ambient: Rgb;
  /** What the baked light is multiplied by, seen from outside and from in a room. */
  bakeTint: Rgb;
  roomTint: Rgb;
  /** The room's tint once the night bake is in, and how far its lamps are up (0 by day, whatever the weather). */
  roomSky: Rgb;
  lamps: number;
  /** 0 day .. 1 night: the city's windows, the lamps. */
  night: number;
  stars: number;
  /** 0..1: how much of the sky is deck. */
  deck: number;
  weather: Weather;
}

const E0 = 3.4; // sunlight outside the air, in the app's units
const SKY_BOOST = 1.6; // the clear sky a little brighter than physics, as a camera's tone curve leaves it
const METER_REF = 1.6, METER_POWER = 0.6, METER_MIN = 0.85, METER_MAX = 8;
/** The sky light the bake is tinted against: the filmed overcast's. */
const BAKE_SKY = 1.8;
/** The direct sun against that bake: a December sun 7–16° up must still read as sunshine beside the filmed overcast. */
const SUN_GAIN = 1.8;
/** The least the baked surfaces get at night (a blue hour held, so the mill's shape still reads). */
const NIGHT_BAKE: Rgb = [0.043, 0.058, 0.098];
const clamp = (x: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, x));
const smooth = (a: number, b: number, x: number) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const lum = (c: Rgb) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
const mul = (c: Rgb, k: number): Rgb => [c[0] * k, c[1] * k, c[2] * k];
const add = (a: Rgb, b: Rgb): Rgb => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const by = (a: Rgb, b: Rgb): Rgb => [a[0] * b[0], a[1] * b[1], a[2] * b[2]];
const blend = (a: Rgb, b: Rgb, t: number): Rgb => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

export function dirOf(b: Bearing): Rgb {
  const el = (b.elevation * Math.PI) / 180, az = (b.azimuth * Math.PI) / 180;
  return [Math.cos(el) * Math.sin(az), Math.sin(el), -Math.cos(el) * Math.cos(az)];
}

let held: { el: number; table: Float32Array; irr: Rgb } | null = null;
/** The clear sky for a sun elevation, kept while the elevation holds to a tenth of a degree. */
function clearSky(elevation: number): { table: Float32Array; irr: Rgb } {
  const el = Math.round(Math.max(-18, elevation) * 10) / 10;
  if (!held || held.el !== el) {
    const table = skyTable(el);
    held = { el, table, irr: skyIrradiance(table) };
  }
  return held;
}

export function computeLook(utc: Date, weather: Weather): Look {
  const sun = sunAt(utc), moon = moonAt(utc);
  const { table: raw, irr } = clearSky(sun.elevation);
  const deck = smooth(0.35, 0.97, weather.cover);
  const through = sunThrough(sun.elevation);
  // What a camera meters on: some of the direct sun (walls take it square on) and the sky.
  const meterClear = lum(mul(through, E0)) * 0.45 + lum(mul(irr, E0 * SKY_BOOST));
  const meter = meterClear * (1 + (weather.under - 1) * deck);
  const exposure = clamp((METER_REF / Math.max(meter, 1e-4)) ** METER_POWER, METER_MIN, METER_MAX);
  const k = E0 * SKY_BOOST * exposure;
  const table = new Float32Array(SKY_W * SKY_H * 3);
  for (let i = 0; i < table.length; i++) table[i] = raw[i] * k;

  const night = smooth(1, -7, sun.elevation);
  const dusk = smooth(10, 1, sun.elevation) * smooth(-7, -1, sun.elevation);
  const sunFull = mul(through, E0 * exposure);
  // The deck: the light under it, tinted slate as it darkens, and warmed a little while the sun is on the horizon.
  const slate: Rgb = blend([0.94, 0.98, 1.05], [0.78, 0.9, 1.06], weather.dark);
  const warm = blend([1, 1, 1], [1.35, 0.98, 0.72], dusk * (1 - 0.6 * weather.dark));
  const deckLum = ((meterClear * weather.under * exposure) / Math.PI) * 1.35 * (1 - 0.22 * weather.dark);
  const townsOnCloud: Rgb = mul([0.034, 0.024, 0.016], night);
  const deckBase = add(mul(by(slate, warm), deckLum), mul(townsOnCloud, deck));
  const deckTop = mul(deckBase, 1.18), deckLow = mul(deckBase, 0.82);
  const nightSky = mul([0.008, 0.013, 0.029], night);
  const glow = mul([0.036, 0.024, 0.014], night);

  const zenith = sampleTable(table, Math.PI / 2, 0);
  // At night a full deck glows with the towns under it; loose clouds are only a shade against the stars.
  const wisp = mul(blend([0.011, 0.015, 0.027], [0.034, 0.024, 0.016], deck), night);
  const cloudLit = add(add(mul(sunFull, 0.27), mul(deckBase, 0.55)), wisp);
  const cloudShade = add(add(mul(zenith, 0.55), mul(deckBase, 0.55)), mul(wisp, 0.6));

  const horizonClear = add(blend(sampleTable(table, 0.035, 1.6), sampleTable(table, 0.035, 3.0), 0.5), add(nightSky, mul(glow, 0.7)));
  const horizon = blend(horizonClear, add(deckLow, mul(glow, 0.4)), Math.max(deck, weather.fog));
  const clearAmbient = add(mul(irr, E0 * SKY_BOOST * exposure), mul(nightSky, Math.PI));
  const ambient = blend(clearAmbient, mul(deckBase, Math.PI * 0.95), deck);

  const seen = 1 - 0.985 * smooth(0.25, 0.95, weather.cover);
  const sunLight = mul(sunFull, seen);
  const moonLight = mul([0.55, 0.68, 0.95], 0.34 * moon.lit * smooth(-1, 12, moon.elevation) * night * (1 - 0.93 * deck));
  const sunDir = dirOf(sun), moonDir = dirOf(moon);
  const bySun = lum(sunLight) >= lum(moonLight);

  // The baked light, against the sky it was baked under: lifted (a camera holds its shadows up), with the sunlit ground's
  // bounce, and some of the blue taken back out as an eye does.
  const bounce = mul(sunLight, Math.max(0, sunDir[1]) * 0.14);
  const onBake = add(mul(ambient, 1.55), by(bounce, [1, 0.94, 0.84]));
  const grey = lum(onBake);
  const tint = mul(blend(onBake, [grey, grey, grey], 0.35), 1 / BAKE_SKY);
  const lit = tint.map((x) => clamp(x, 0.012, 1.25)) as Rgb;
  const bakeTint = lit.map((x, i) => Math.max(x, NIGHT_BAKE[i] * night)) as Rgb;
  // In a room the eye opens up (half the way), and at night the lamps are what there is: warm, until the lamps are baked.
  const level = Math.max(lum(lit), 0.012);
  const opened = mul(lit, clamp(Math.sqrt(level) / level, 0.8, 2.4));
  const roomTint = blend(opened, [0.34, 0.23, 0.13], night * (1 - clamp((lum(opened) - 0.1) / 0.25)));
  // With the lamps baked (baked.ts), the day bake keeps only what the sky sends in: the lamps are added to it.
  const roomSky = blend(opened, bakeTint, night);

  const sunL = lum(sunLight);
  const bounced = sunL > 0 ? blend(mul(sunLight, 1 / sunL), [1, 1, 1], 0.6) : ([0, 0, 0] as Rgb);
  const fill = add(mul(bounced, 0.45 * sunL), mul([0.5, 0.66, 1], 0.2 * night));

  return {
    sun, moon, sunDir, moonDir,
    keyDir: bySun ? sunDir : moonDir, keyColor: bySun ? mul(sunLight, SUN_GAIN) : moonLight,
    fill, eye: 1 + 0.9 * night, roomEye: 1 + 0.15 * night, water: 1 - 0.45 * clamp(sunL / 2.4),
    table, discColor: mul(through, E0 * exposure * 9 * seen), cloudLit, cloudShade, deckTop, deckLow, nightSky, glow,
    horizon, ambient, bakeTint, roomTint, roomSky, lamps: night,
    night: Math.max(night, smooth(0.8, 1, weather.dark) * 0.35), stars: smooth(-5, -12, sun.elevation) * (1 - deck),
    deck, weather,
  };
}

/** Lightning at a clock (s), 0..1: one strike in each 6.5 s, at a time and strength the strike's number gives, a flash
 * and one weaker return within half a second (never more than two pulses a strike). */
export function lightning(time: number): number {
  const k = Math.floor(time / 6.5);
  const a = time - (k * 6.5 + 1 + hash01(k, 71) * 4);
  if (a < 0 || a > 0.5) return 0;
  const first = Math.exp(-a * 20), back = a > 0.18 ? 0.65 * Math.exp(-(a - 0.18) * 14) : 0;
  return Math.max(first, back) * (0.35 + 0.65 * hash01(k, 72));
}
