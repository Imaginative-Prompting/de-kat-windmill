// KNMI FH and FX are tenths of m/s over the preceding hour. DD describes the last ten minutes.
// The 11:00, 12:00, 13:00 CET samples are hours ending at 10, 11, 12 UTC.
export const knmiUrl = "https://www.daggegevens.knmi.nl/klimatologie/uurgegevens?" + new URLSearchParams({
  stns: "240:225:249", vars: "DD:FH:FX", start: "2026113010", end: "2026113012",
});
const stations = [240, 225, 249] as const;
type Station = typeof stations[number];
interface Observation { station: Station; speed10: number; dd: number; gust10: number }

export function measuredMorning(csv: string) {
  if (!/^#\s*STN,\s*YYYYMMDD,\s*HH,\s*DD,\s*FH,\s*FX\s*$/m.test(csv)) throw new Error("unexpected KNMI column header");
  const observations = new Map<string, Observation>();
  for (const row of csv.split(/\r?\n/)) {
    if (!row.trim() || row.trimStart().startsWith("#")) continue;
    const fields = row.split(",").map(s => s.trim());
    const [station, date, hour, direction, mean, gust] = fields.map(Number);
    if (date !== 20261130 || !stations.includes(station as Station) || ![10,11,12].includes(hour)) continue;
    if (fields.length !== 6 || fields.some(v => !/^\d+$/.test(v)) || mean < 0 || gust < mean ||
      direction > 360 && direction !== 990) return null;
    const key = station + "/" + hour;
    if (observations.has(key)) throw new Error("duplicate KNMI observation " + key);
    observations.set(key, { station: station as Station, speed10: mean/10, dd: direction, gust10: gust/10 });
  }
  if (observations.size !== 9) return null;
  const records = [];
  for (const hour of [10, 11, 12]) {
    const measurements = stations.map(station => observations.get(station + "/" + hour)!);
    const primary = measurements[0];
    // Use the nearest station, Schiphol, for speed and gust. If its DD is calm/variable,
    // use a neighbouring station's reported direction and keep that station id with the result.
    const bearing = measurements.find(obs => obs.dd > 0 && obs.dd <= 360);
    if (!bearing && primary.speed10 > 0) return null;
    records.push({ time: `2026-11-30T${hour + 1}:00:00+01:00`, speed10: primary.speed10,
      fromDeg: (bearing?.dd ?? 0) % 360, gust10: primary.gust10, speedStation: primary.station,
      directionStation: bearing?.station ?? null, measurements });
  }
  return { source: "KNMI hourly observations at Schiphol (240) with IJmuiden (225) and Berkhout (249) retained",
    provisional: false, location: "De Kat, 52.475 N, 4.818 E (nearby station observations)", timezone: "Europe/Amsterdam",
    sourceUrl: knmiUrl, start: records[0].time, end: records[2].time, records, speedKind: "preceding-hour-mean" };
}
