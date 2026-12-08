// The clouds' noise (open-sky.ts): a tiling fractal value noise, its values spread evenly over 0..1 (so "cover 0.7"
// covers 70 % of the sky). Red and green are two independent fields. Seeded: the same clouds every run and machine.

export const NOISE_SIZE = 256;

function lattice(seed: number, period: number): (x: number, y: number) => number {
  const v = new Float32Array(period * period);
  let s = seed >>> 0;
  for (let i = 0; i < v.length; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    v[i] = s / 4294967296;
  }
  return (x, y) => v[(((y % period) + period) % period) * period + (((x % period) + period) % period)];
}

function field(seed: number): Float32Array {
  const out = new Float32Array(NOISE_SIZE * NOISE_SIZE);
  let amp = 1;
  for (let octave = 0, period = 8; period <= 128; octave++, period *= 2) {
    const at = lattice(seed + octave * 7919, period);
    for (let y = 0; y < NOISE_SIZE; y++) {
      for (let x = 0; x < NOISE_SIZE; x++) {
        const px = (x / NOISE_SIZE) * period, py = (y / NOISE_SIZE) * period;
        const i = Math.floor(px), j = Math.floor(py);
        let fx = px - i, fy = py - j;
        fx = fx * fx * (3 - 2 * fx);
        fy = fy * fy * (3 - 2 * fy);
        out[y * NOISE_SIZE + x] += amp * ((at(i, j) * (1 - fx) + at(i + 1, j) * fx) * (1 - fy) + (at(i, j + 1) * (1 - fx) + at(i + 1, j + 1) * fx) * fy);
      }
    }
    amp *= 0.55;
  }
  return out;
}

/** Each value replaced by its rank: an even spread over 0..1. */
function levelled(values: Float32Array): Float32Array {
  const order = Array.from(values.keys()).sort((a, b) => values[a] - values[b]);
  const out = new Float32Array(values.length);
  order.forEach((i, rank) => { out[i] = rank / (values.length - 1); });
  return out;
}

export function cloudNoise(): Uint8Array {
  const r = levelled(field(20261130)), g = levelled(field(52474));
  const out = new Uint8Array(NOISE_SIZE * NOISE_SIZE * 4);
  for (let i = 0; i < r.length; i++) out.set([Math.round(r[i] * 255), Math.round(g[i] * 255), 0, 255], i * 4);
  return out;
}
