// Resolve inputs asynchronously once. Sampling a resolved source is deterministic and does no I/O.
import replay from "./data/morning-2026-11-30.json" with { type: "json" };
import { bodyShadow, createWind, kaimalSeries, logProfile, seedFraction } from "./wind.ts";
import type { WindOptions, WindSource } from "./wind.ts";

export type WeatherMode = "live" | "replay-2026-11-30" | "manual";
export interface ReferenceWind { speed10: number; fromDeg: number; gust10: number }
interface RecordAt extends ReferenceWind { unix: number }
export interface WeatherSelection {
  mode: WeatherMode; wind: WindSource; source: string; provisional: boolean;
  /** Weather timestamp at simulation time zero (UTC seconds), null for sliders. */
  originUnix: number | null;
  referenceAt: (elapsedS: number) => ReferenceWind;
}
export interface WeatherOptions {
  mode?: WeatherMode;
  manual?: WindOptions;
  seed?: number;
  /** Offset of time zero from 11:00 CET in the morning replay. */
  replayOffsetS?: number;
  fetch?: typeof globalThis.fetch;
}
const radians = Math.PI / 180;
const vars = ["wind_speed_10m", "wind_direction_10m", "wind_gusts_10m"] as const;
const defaultManual: WindOptions = { speed10: 6, fromDeg: 180 };
const replayRows = replay.records.map(p => ({ ...p, unix: Date.parse(p.time)/1000 }));
export const replayStartUnix = Date.parse(replay.start)/1000;
// Three exterior camera matches put the cap at about -101 degrees yaw.
export const filmedHeadingDeg = 191;
export const filmedOffsetS = Date.parse("2026-11-30T12:20:14+01:00")/1000 - replayStartUnix;
export const forecastUrl = "https://api.open-meteo.com/v1/forecast?" + new URLSearchParams({
  latitude: "52.475", longitude: "4.818", current: vars.join(","), hourly: vars.join(","),
  wind_speed_unit: "ms", timeformat: "unixtime", timezone: "GMT", forecast_days: "2",
});

function timeline(rows: RecordAt[], origin: number, seed: number, precedingHourMean = false) {
  const typicalSpeed = rows.reduce((sum, p) => sum + p.speed10, 0) / rows.length;
  const noise = kaimalSeries(seed, typicalSpeed);
  function at(unix: number): ReferenceWind {
    // Current plus the two-day hourly forecast contains at most 49 knots.
    const hi = rows.findIndex(p => p.unix >= unix);
    if (hi <= 0) return hi === 0 ? rows[0] : rows[rows.length - 1];
    const a = rows[hi - 1], b = rows[hi], f = (unix - a.unix) / (b.unix - a.unix);
    const turn = ((b.fromDeg - a.fromDeg + 540) % 360) - 180;
    return { speed10: precedingHourMean ? b.speed10 : a.speed10 + (b.speed10 - a.speed10) * f, fromDeg: (a.fromDeg + f * turn + 360) % 360,
      gust10: b.gust10 }; // gust maximum describes the period ending at b
  }
  const wind: WindSource = { sample(t, x, y, z) {
    const unix = origin + t;
    const ref = at(unix), ux = Math.sin(ref.fromDeg*radians), uy = Math.cos(ref.fromDeg*radians);
    const along = ux*x + uy*y, across = -uy*x + ux*y;
    const tau = unix + (along + .35 * across + .18 * (z - 10)) / Math.max(.5, ref.speed10);
    const hour = Math.floor(tau / 3600), phase = tau - hour * 3600;
    // The timestamp of a gust is unknown. Place one smooth 20 s peak inside each clock hour using its seed.
    const center = 60 + 3480 * seedFraction(seed + hour);
    const pulse = Math.abs(phase - center) < 10 ? Math.cos(Math.PI * (phase-center)/20) ** 2 : 0;
    const upper = Math.max(ref.speed10, ref.gust10);
    const background = Math.max(0, Math.min(upper, ref.speed10 * (1 + 0.12 * noise(tau))));
    const speed = (background + pulse * (upper - background)) * logProfile(z) * bodyShadow(along, across, z);
    const fromDeg = (ref.fromDeg + 2 * Math.sin(tau * 2 * Math.PI/151 + seedFraction(seed)*2*Math.PI) + 360) % 360;
    return { east: -speed*Math.sin(fromDeg*radians), north: -speed*Math.cos(fromDeg*radians), speed, fromDeg };
  } };
  return { originUnix: origin, wind, referenceAt: (t: number) => {
    const { speed10, fromDeg, gust10 } = at(origin + t);
    return { speed10, fromDeg, gust10 };
  } };
}

export function morningWeather(offsetS = 0, seed = 20261130): WeatherSelection {
  if (!Number.isFinite(offsetS) || !Number.isFinite(seed)) throw new RangeError("invalid replay origin or seed");
  return { mode: "replay-2026-11-30", source: replay.source, provisional: replay.provisional,
    ...timeline(replayRows, replayStartUnix + offsetS, seed, replay.speedKind === "preceding-hour-mean") };
}
const object = (v: unknown): Record<string, unknown> => {
  if (!v || typeof v !== "object") throw new Error("missing weather object");
  return v as Record<string, unknown>;
};
function recordAt(unix: unknown, speed10: unknown, fromDeg: unknown, gust10: unknown): RecordAt {
  if (typeof unix !== "number" || !Number.isFinite(unix) || typeof speed10 !== "number" || !Number.isFinite(speed10) || speed10 < 0 ||
    typeof fromDeg !== "number" || !Number.isFinite(fromDeg) || fromDeg < 0 || fromDeg > 360 ||
    typeof gust10 !== "number" || !Number.isFinite(gust10) || gust10 < 0) throw new Error("invalid wind observation");
  return { unix, speed10, fromDeg, gust10 };
}
function liveRows(payload: unknown) {
  const data = object(payload), current = object(data.current), hourly = object(data.hourly);
  for (const key of ["current_units", "hourly_units"]) {
    const units = object(data[key]);
    if (units.time !== "unixtime" || units[vars[0]] !== "m/s" || units[vars[1]] !== "°" || units[vars[2]] !== "m/s") {
      throw new Error("unexpected weather units");
    }
  }
  const now = recordAt(current.time, current[vars[0]], current[vars[1]], current[vars[2]]);
  const times = hourly.time, [speeds, dirs, gusts] = vars.map(v => hourly[v]);
  if (!Array.isArray(times) || !Array.isArray(speeds) || !Array.isArray(dirs) || !Array.isArray(gusts) ||
      !times.length || [speeds, dirs, gusts].some(a => a.length !== times.length)) throw new Error("invalid hourly series");
  const rows = [now];
  for (let i = 0; i < times.length; i++) {
    if (!Number.isFinite(times[i]) || (i > 0 && times[i] <= times[i - 1])) throw new Error("invalid hourly clock");
    if (times[i] > now.unix) rows.push(recordAt(times[i], speeds[i], dirs[i], gusts[i]));
  }
  if (rows.length < 2) throw new Error("missing hourly forecast");
  return rows;
}

/** Live model weather by default. A transport, timeout or data failure quietly selects the supplied manual sliders. */
export async function loadWeather(options: WeatherOptions = {}): Promise<WeatherSelection> {
  const mode = options.mode ?? "live";
  if (mode === "replay-2026-11-30") return morningWeather(options.replayOffsetS, options.seed);
  if (mode === "live") {
    try {
      const response = await (options.fetch ?? globalThis.fetch)(forecastUrl, { signal: AbortSignal.timeout(5000) });
      if (!response.ok) throw new Error("weather unavailable");
      const rows = liveRows(await response.json());
      return { mode, source: "Open-Meteo current and hourly model wind", provisional: false,
        ...timeline(rows, rows[0].unix, options.seed ?? 1) };
    } catch { /* Use the same sliders as manual mode for this selection. */ }
  }
  const manual = options.manual ?? defaultManual;
  return { mode: "manual", source: "Manual wind sliders", provisional: false, originUnix: null,
    wind: createWind({ ...manual, seed: options.seed ?? manual.seed }),
    referenceAt: () => ({ speed10: manual.speed10, fromDeg: manual.fromDeg, gust10: manual.speed10 }) };
}
