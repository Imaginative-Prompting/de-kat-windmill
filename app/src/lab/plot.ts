import type { Reading, Signal } from "./readings.ts";

function surface(canvas: HTMLCanvasElement) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const ratio = Math.min(devicePixelRatio || 1, 3);
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio);
  }
  const c = canvas.getContext("2d")!;
  c.setTransform(ratio, 0, 0, ratio, 0, 0); c.clearRect(0, 0, w, h);
  c.font = '11px -apple-system, sans-serif';
  return { w, h, c };
}

export function plotTrace(canvas: HTMLCanvasElement, points: Reading[], signal: Signal, colour: string) {
  const view = surface(canvas);
  if (!view || !points.length) return;
  const { c, w, h } = view, end = points.at(-1)!.timeS;
  const values = points.map(p => p[signal]);
  const min = Math.min(0, ...values), max = Math.max(0, ...values);
  const scale = 10 ** Math.floor(Math.log10(Math.max(1, max - min)));
  const low = Math.floor(min / scale) * scale, high = Math.max(low + scale, Math.ceil(max / scale) * scale);
  const left = 26, top = 9, bottom = h - 8;
  const y = (v: number) => bottom - (v - low) / (high - low) * (bottom - top);
  c.fillStyle = signal === "rpm" ? "#c4d8d4" : "#51605b";
  c.strokeStyle = signal === "rpm" ? "#426266" : "#d3dcd2";
  c.lineWidth = 1; c.textAlign = "left";
  for (const v of [low, high]) {
    c.fillText(String(v), 0, y(v) + 3);
    c.beginPath(); c.moveTo(left, y(v)); c.lineTo(w, y(v)); c.stroke();
  }
  c.strokeStyle = colour; c.fillStyle = colour; c.lineWidth = 2;
  c.beginPath();
  for (const [i, p] of points.entries()) {
    const x = left + (1 + (p.timeS - end) / 60) * (w - left - 3);
    if (!i) c.moveTo(x, y(p[signal])); else c.lineTo(x, y(p[signal]));
  }
  c.stroke(); c.beginPath(); c.arc(w - 3, y(values.at(-1)!), 2.5, 0, Math.PI * 2); c.fill();
}

export function plotSizes(canvas: HTMLCanvasElement, values: number[]) {
  const view = surface(canvas); if (!view) return;
  const { c, w, h } = view, left = 30, right = w - 16, bottom = h - 20, top = 10;
  const x = (fraction: number) => left + fraction * (right - left);
  const y = (percent: number) => bottom - percent / 100 * (bottom - top);
  c.fillStyle = "#51605b"; c.strokeStyle = "#d3dcd2"; c.lineWidth = 1;
  for (const v of [0, 50, 100]) {
    c.textAlign = "left"; c.fillText(String(v), 0, y(v) + 3);
    c.beginPath(); c.moveTo(left, y(v)); c.lineTo(right, y(v)); c.stroke();
  }
  c.textAlign = "center";
  ["2", "20", "200", "2k", "20k"].forEach((v, i) => c.fillText(v, x(i/4), h - 4));
  const sieve = x(Math.log10(75 / 2) / 4);
  c.setLineDash([3, 3]); c.strokeStyle = "#687975"; c.beginPath(); c.moveTo(sieve, top); c.lineTo(sieve, bottom); c.stroke(); c.setLineDash([]);
  c.fillText("75 µm", sieve, top + 10);
  c.lineWidth = 2.5; c.strokeStyle = "#0072b2"; c.beginPath();
  values.forEach((v, i) => { const xx = x(i / (values.length - 1)); if (i) c.lineTo(xx, y(v)); else c.moveTo(xx, y(v)); });
  c.stroke();
}
