// Where the sun and the moon stand over the mill: pure astronomy, no three.js.
// Sun: the NOAA solar calculator's formulae (Meeus, Astronomical Algorithms), good to ~0.01°. Moon: the Astronomical
// Almanac's low-precision series, good to ~1°, enough to hang a moon in a sky.

/** The mill: dimensions.json site.origin_rd (RD New 116312.2, 498741.13) in WGS 84. */
export const SITE = { lat: 52.4741, lon: 4.8161 } as const;

export interface Bearing {
  /** Compass bearing, degrees: 0 north, 90 east. */
  azimuth: number;
  /** Degrees above the horizon, as seen (refraction included). */
  elevation: number;
}

const RAD = Math.PI / 180;
const wrap = (d: number) => ((d % 360) + 360) % 360;
const julian = (utc: Date) => utc.getTime() / 86400000 + 2440587.5;

/** The sun's apparent ecliptic longitude and the obliquity (degrees). */
function ecliptic(jd: number): { lambda: number; eps: number } {
  const T = (jd - 2451545) / 36525;
  const L0 = 280.46646 + T * (36000.76983 + T * 0.0003032);
  const M = (357.52911 + T * (35999.05029 - 0.0001537 * T)) * RAD;
  const C = Math.sin(M) * (1.914602 - T * (0.004817 + 0.000014 * T)) + Math.sin(2 * M) * (0.019993 - 0.000101 * T) + Math.sin(3 * M) * 0.000289;
  const omega = (125.04 - 1934.136 * T) * RAD;
  const eps0 = 23 + (26 + (21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))) / 60) / 60;
  return { lambda: wrap(L0 + C - 0.00569 - 0.00478 * Math.sin(omega)), eps: eps0 + 0.00256 * Math.cos(omega) };
}

/** An ecliptic position seen from the site. */
function seen(jd: number, lambda: number, beta: number, eps: number, lat: number, lon: number): Bearing {
  const l = lambda * RAD, b = beta * RAD, e = eps * RAD;
  const dec = Math.asin(Math.sin(b) * Math.cos(e) + Math.cos(b) * Math.sin(e) * Math.sin(l));
  const ra = Math.atan2(Math.sin(l) * Math.cos(e) - Math.tan(b) * Math.sin(e), Math.cos(l));
  const H = (siderealDeg(jd) + lon) * RAD - ra, p = lat * RAD;
  const el = Math.asin(Math.sin(p) * Math.sin(dec) + Math.cos(p) * Math.cos(dec) * Math.cos(H)) / RAD;
  const az = Math.atan2(-Math.cos(dec) * Math.sin(H), Math.sin(dec) * Math.cos(p) - Math.cos(dec) * Math.sin(p) * Math.cos(H)) / RAD;
  // Refraction (Sæmundsson), arc minutes; fades out well below the horizon.
  const lift = el > -1.5 ? 1.02 / Math.tan((el + 10.3 / (el + 5.11)) * RAD) / 60 : 0;
  return { azimuth: wrap(az), elevation: el + lift };
}

/** Greenwich mean sidereal time, degrees: how far the stars have turned. */
export function siderealDeg(jd: number): number {
  const T = (jd - 2451545) / 36525;
  return wrap(280.46061837 + 360.98564736629 * (jd - 2451545) + T * T * 0.000387933);
}

export function sunAt(utc: Date, lat: number = SITE.lat, lon: number = SITE.lon): Bearing {
  const jd = julian(utc), s = ecliptic(jd);
  return seen(jd, s.lambda, 0, s.eps, lat, lon);
}

export function moonAt(utc: Date, lat: number = SITE.lat, lon: number = SITE.lon): Bearing & { lit: number } {
  const jd = julian(utc), d = jd - 2451545, s = ecliptic(jd);
  const M = (134.963 + 13.064993 * d) * RAD, F = (93.272 + 13.22935 * d) * RAD;
  const lambda = wrap(218.316 + 13.176396 * d + 6.289 * Math.sin(M)), beta = 5.128 * Math.sin(F);
  const apart = Math.cos(beta * RAD) * Math.cos((lambda - s.lambda) * RAD);
  return { ...seen(jd, lambda, beta, s.eps, lat, lon), lit: (1 - apart) / 2 };
}

/** The last Sunday of a month (0-based), at 01:00 UTC: where European summer time starts and ends. */
function lastSunday(year: number, month: number): number {
  const end = new Date(Date.UTC(year, month + 1, 0, 1));
  return end.getTime() - end.getUTCDay() * 86400000;
}

/** Hours the Netherlands is ahead of UTC at an instant: 2 in summer time, else 1. */
export function dutchOffset(utc: Date): number {
  const y = utc.getUTCFullYear(), t = utc.getTime();
  return t >= lastSunday(y, 2) && t < lastSunday(y, 9) ? 2 : 1;
}

/** The instant a clock at the mill reads `minutes` after midnight on `date` ("YYYY-MM-DD"). */
export function fromDutch(date: string, minutes: number): Date {
  const [y, m, d] = date.split("-").map(Number);
  const wall = Date.UTC(y, m - 1, d) + minutes * 60000;
  return new Date(wall - dutchOffset(new Date(wall - 3600000)) * 3600000);
}

/** The mill's clock at an instant: its date and minutes after midnight. */
export function toDutch(utc: Date): { date: string; minutes: number } {
  const local = new Date(utc.getTime() + dutchOffset(utc) * 3600000);
  return { date: local.toISOString().slice(0, 10), minutes: local.getUTCHours() * 60 + local.getUTCMinutes() + local.getUTCSeconds() / 60 };
}
