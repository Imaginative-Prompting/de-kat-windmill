import model from "../../../../blender/dimensions.json" with { type: "json" };
import { G } from "../kinematics.ts";

export interface GrindGeometry {
  readonly bedRadiusM: number;
  readonly innerRadiusM: number;
  readonly runnerMassKg: number; // each stone, as in the drive inertia estimate
  readonly widthM: number;
  readonly trackRadiiM: readonly [number, number];
}

function fromModel(pair: "n" | "s"): GrindGeometry {
  const d = model.dims;
  const { diameter, width, track_radii: [inner, outer] } = d[`runners.${pair}`].value;
  return { bedRadiusM: d["beds.diameter"].value / 2, innerRadiusM: d["spindles.section"].value / 2,
    runnerMassKg: Math.PI * (diameter / 2) ** 2 * width * 2700, widthM: width, trackRadiiM: [inner, outer] };
}

export const pairGeometry = { n: fromModel("n"), s: fromModel("s") };
export const sectorCount = 24;
export const ringCount = 10;
export const sectorRad = 2 * Math.PI / sectorCount;
const traction = .32; // Estimated limiting dry material/stone friction under load.

export function contactLayout(g: GrindGeometry) {
  const { bedRadiusM: bed, innerRadiusM: eye, widthM: width, runnerMassKg: kg } = g;
  if (![bed, eye, width, kg, ...g.trackRadiiM].every(Number.isFinite) || eye < 0 || bed <= eye ||
    width <= 0 || kg <= 0 || g.trackRadiiM.some(r => r - width / 2 < eye || r + width / 2 > bed)) {
    throw new RangeError("runner tracks must lie on the annular bed with positive width and weight");
  }
  const edges = Array.from({ length: ringCount + 1 }, (_, r) => eye + (bed - eye) * r / ringCount);
  const areas = edges.slice(1).map((hi, r) => sectorRad * (hi ** 2 - edges[r] ** 2) / 2);
  const contacts = g.trackRadiiM.map(track => {
    const strips = [];
    for (let r = 0; r < ringCount; r++) {
      const lo = Math.max(edges[r], track - width / 2), hi = Math.min(edges[r + 1], track + width / 2);
      if (hi <= lo) continue;
      // Uniform pressure across the contact strip. Integrate |r - track| dr
      // analytically, including a strip that straddles the rolling centre.
      const primitive = (x: number) => (x - track) * Math.abs(x - track) / 2;
      const fullNm = traction * kg * G / width * (primitive(hi) - primitive(lo));
      const covered = Math.min(1, sectorRad * (hi ** 2 - lo ** 2) / (2 * areas[r]));
      strips.push({ ring: r, fullNm, covered });
    }
    return strips;
  });
  // Destination of rake discharge: distribute at uniform depth within the actual tracks.
  const weights = areas.map((_, r) => {
    const intervals = g.trackRadiiM.map(t => [Math.max(edges[r], t - width / 2), Math.min(edges[r + 1], t + width / 2)])
      .filter(([lo, hi]) => hi > lo).sort(([a], [b]) => a - b);
    let area = 0, end = edges[r];
    for (const [lo, hi] of intervals) {
      if (hi > end) area += hi ** 2 - Math.max(lo, end) ** 2;
      end = Math.max(end, hi);
    }
    return area;
  });
  const total = weights.reduce((a, b) => a + b, 0);
  return { areas, contacts, sweepWeights: weights.map(w => w / total) };
}
