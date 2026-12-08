// Run under the project GPU queue. Native browser DSP, exclusively into an OfflineAudioContext.
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createServer } from "../../app/node_modules/vite/dist/node/index.js";
import { quietBrowser } from "../browser.mjs";

const { chromium, webkit } = await quietBrowser();

const root = fileURLToPath(new URL("../../", import.meta.url));
if (!process.argv[2]) throw new Error("Usage: node tools/audio/render.mjs OUTPUT [--webkit|--smoke|--webkit-smoke]");
const out = path.resolve(process.argv[2]);
const smoke = ["--smoke", "--webkit-smoke"].includes(process.argv[3]);
const server = await createServer({ configFile: false, root: path.join(root, "app"),
  cacheDir: path.join(root, "local/audio/vite-cache"),
  server: { host: "127.0.0.1", port: 0, hmr: false, watch: null, fs: { allow: [root] } },
  optimizeDeps: { noDiscovery: true }, logLevel: "error",
  plugins: [{ name: "offline-audio-document", configureServer(vite) {
    vite.middlewares.use("/audio-lab", (_req, res) => {
      res.setHeader("Content-Type", "text/html"); res.end("<!doctype html><title>Offline mill audio</title>");
    });
  } }],
});
let browser;
try {
  await server.listen();
  browser = await (["--webkit", "--webkit-smoke"].includes(process.argv[3]) ? webkit : chromium).launch({ headless: true });
  const page = await browser.newPage();
  // Fail closed if a future edit attempts to open the real-time audio device.
  await page.addInitScript(() => {
    class ForbiddenAudioContext { constructor() { throw new Error("OfflineAudioContext only"); } }
    window.AudioContext = ForbiddenAudioContext;
    window.webkitAudioContext = ForbiddenAudioContext;
  });
  await page.goto(new URL("audio-lab", server.resolvedUrls.local[0]).href);
  await mkdir(out, { recursive: true });
  const jobs = smoke ? [["bft4", "mix", "bed", 4]] : [
    ...["idle", "bft4", "bft5", "brake", "chisels"].map(s => [s, "mix"]),
    ["bft4", "stone", "bed"], ["bft4", "stone", "far"], ["bft4", "sails", "river"],
    ["bft4", "cap", "cap"], ["bft4", "lantern", "drive"], ["bft4", "lower", "drive"],
    ["chisels", "impacts", "tub"], ["brake", "brake", "cap"],
    ...["idle", "bft4", "bft5", "brake", "chisels"].map(s => [s, "mix", null, 20, 1]),
  ];
  for (const [scene, stem, camera, duration, volume] of jobs) {
    const { pcm, ...record } = await page.evaluate(async ([scene, stem, camera, duration, volume, url]) => {
      const { render } = await import(url);
      return render(scene, stem, camera, duration, volume);
    }, [scene, stem, camera, duration, volume, "/@fs/" + path.join(root, "tools/audio/lab.ts")]);
    const bytes = Buffer.from(pcm, "base64"), header = Buffer.alloc(44);
    header.write("RIFF"); header.writeUInt32LE(bytes.length + 36, 4); header.write("WAVEfmt ", 8);
    header.writeUInt32LE(16, 16); header.writeUInt16LE(1, 20); header.writeUInt16LE(2, 22);
    header.writeUInt32LE(record.hz, 24); header.writeUInt32LE(record.hz * 4, 28);
    header.writeUInt16LE(4, 32); header.writeUInt16LE(16, 34); header.write("data", 36);
    header.writeUInt32LE(bytes.length, 40);
    const id = [scene, stem === "mix" ? null : stem, camera, volume === 1 ? "max" : null].filter(Boolean).join("-");
    await writeFile(path.join(out, id + ".wav"), Buffer.concat([header, bytes]));
    await writeFile(path.join(out, id + ".json"), JSON.stringify(record) + "\n");
    console.log(id, bytes.length / 4, "stereo frames, peak", record.peak.toFixed(4));
  }
} finally {
  try { await browser?.close(); } finally { await server.close(); }
}
