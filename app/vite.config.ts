import { defineConfig } from "vite";
import type { Plugin } from "vite";
import { createHash } from "node:crypto";
import { constants, copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { isNightFile } from "./tools/night-bake-files.ts";

// public/ also holds the whole material library (textures/, ~400 MB) and environments (env/) from other lanes. Vite would
// copy all of it into every build, so the build copies only what the app loads: models/, the basis transcoder, the
// lighting preset and its sky, the city (tools/city/build_city.py), and the texture files the asset step listed in
// textures/ship.json. The dev server still
// serves all of public/.
const shipRoot = process.env.WINDMILL_SHIP_ROOT ? resolve(process.env.WINDMILL_SHIP_ROOT) : fileURLToPath(new URL("public", import.meta.url));
const SHIP = ["models/index.json", "models/mill-grey.glb", "models/mill-grey.tracks.json", "models/mill-grey.gate.json", "models/mill-grey.visible.json", "basis", "env/lighting.json", "env/hdri/overcast_30nov_1k.hdr", "textures/ship.json", "city"];
// The mill's sound bank (public/audio/*.wav: local media, rebuilt by tools/audio/prepare.py, never in git). The sample
// names are the audio lane's own list (src/audio/index.ts `samples`). A build ships the bank and tells the app whether
// it has all of it (__MILL_AUDIO__): without it the sound control stays hidden and nothing is fetched (no 404s).
const MILL_SAMPLES = (() => {
  const src = readFileSync(fileURLToPath(new URL("src/audio/index.ts", import.meta.url)), "utf8");
  const list = /const samples = \[([^\]]+)\]/.exec(src)?.[1] ?? "";
  return [...list.matchAll(/"([a-z-]+)"/g)].map((m) => `audio/${m[1]}.wav`);
})();
const hasAudio = () => MILL_SAMPLES.length > 0 && MILL_SAMPLES.every((f) => existsSync(join(shipRoot,f)));
const shipList = (root: string) => {
  const f = join(root, "textures/ship.json");
  return existsSync(f) ? (JSON.parse(readFileSync(f, "utf8")) as { files: string[] }).files : [];
};

// The normal loader asks for the catalog, tracks and five areas' probe grids in dependency order.
function startupAssets(): Plugin {
  let href = "";
  return {
    name: "mill-startup-assets",
    apply: "build",
    buildStart() {
      const root = shipRoot;
      const shipped = [...new Set([...SHIP, ...shipList(root)])];
      const entries = shipped
        .filter((name) => name.endsWith(".json") && name !== "textures/ship.json" && !isNightFile(name) && existsSync(join(root, name)))
        .map((name) => [name, JSON.parse(readFileSync(join(root, name), "utf8"))]);
      const files: Record<string, [number, number]> = {};
      const chunks: Buffer[] = [];
      let offset = 0;
      for (const name of shipped.filter((path) => path.startsWith("textures-preview/") && path.endsWith(".ktx2"))) {
        const bytes = readFileSync(join(root, name));
        files[name] = [offset, bytes.length];
        chunks.push(bytes);
        offset += bytes.length;
      }
      if (chunks.length) {
        const bytes = Buffer.concat(chunks);
        const hash = createHash("sha256").update(bytes).digest("hex").slice(0, 20);
        const url = `assets/mill-previews-${hash}.bin`;
        this.emitFile({ type: "asset", fileName: url, source: bytes });
        entries.push(["textures/preview-pack.json", { url, files }]);
      }
      const source = JSON.stringify(Object.fromEntries(entries));
      const hash = createHash("sha256").update(source).digest("hex").slice(0, 20);
      href = `assets/mill-metadata-${hash}.json`;
      this.emitFile({ type: "asset", fileName: href, source });
    },
    transformIndexHtml(_html, ctx) {
      if (!ctx.filename.endsWith("/index.html")) return;
      // WebKit fetched a rel=preload twice on the cold no-store route. Share the actual
      // request promise with the parser, which also preserves overlap with module download.
      return [{
        tag: "script", attrs: { "data-mill-metadata": `./${href}` }, injectTo: "head-prepend",
        children: "{ const s=document.currentScript; s.start=()=>s.metadata ??= fetch(s.dataset.millMetadata).then(r=>r.ok?r.json():null).catch(()=>null); if(!window.__millPacket)s.start() }",
      }];
    },
  };
}

function shipPublic(): Plugin {
  let outDir = "dist";
  return {
    name: "ship-public",
    apply: "build",
    configResolved(c) {
      outDir = c.build.outDir;
    },
    closeBundle() {
      const root = shipRoot;
      const copy = (dir: string) => {
        for (const f of readdirSync(dir)) {
          const src = join(dir, f), dst = join(outDir, relative(root, src));
          if (statSync(src).isDirectory()) copy(src);
          else { mkdirSync(join(dst, ".."), { recursive: true }); copyFileSync(src, dst, constants.COPYFILE_FICLONE); }
        }
      };
      const one = (src: string) => { const dst = join(outDir, relative(root, src)); mkdirSync(join(dst, ".."), { recursive: true }); copyFileSync(src, dst, constants.COPYFILE_FICLONE); };
      for (const d of [...SHIP, ...shipList(root), ...(hasAudio() ? MILL_SAMPLES : [])]) {
        const p = join(root, d);
        if (!existsSync(p)) continue;
        if (statSync(p).isDirectory()) copy(p);
        else one(p);
      }
    },
  };
}

// The app reads ../spec/drive.json (the review's, read-only) at build time. `base: "./"` so the build runs from any
// path (a LAN serve).
export default defineConfig({
  base: "./",
  server: { fs: { allow: [fileURLToPath(new URL("..", import.meta.url))] } },
  build: {
    target: "es2022", chunkSizeWarningLimit: 1500, copyPublicDir: false,
    // Two pages: the mill, and the simulation work's sim lab (lab.html, src/lab/**).
    rolldownOptions: {
      input: { main: fileURLToPath(new URL("index.html", import.meta.url)), lab: fileURLToPath(new URL("lab.html", import.meta.url)) },
    },
  },
  define: { __MILL_AUDIO__: JSON.stringify(hasAudio()) },
  plugins: [startupAssets(), shipPublic()],
});
