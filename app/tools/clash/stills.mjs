// The clash gate's stills: the app (dist-check) in quiet Chrome for Testing, the GLB under test served in place of the
// model, the machine posed at each clash's worst state, the two parts lit (orange, blue), a marker on the spot, the
// camera backed off into open space. One PNG per clash, numbered as in report.md.
import { createServer } from "node:http";
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, statSync } from "node:fs";
import { extname, join } from "node:path";
import { quietBrowser } from "../../../tools/browser.mjs";

const { chromium } = await quietBrowser();

export async function stills({ app, glb, out, clashes }) {
  const dist = join(app, "dist-check");
  if (!existsSync(join(dist, "index.html"))) execFileSync("npm", ["run", "build:check"], { cwd: app, stdio: "inherit" });
  const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".wasm": "application/wasm", ".glb": "model/gltf-binary" };
  const glbBytes = readFileSync(glb);
  const server = createServer((req, res) => {
    const path = decodeURIComponent(new URL(req.url, "http://x").pathname);
    if (path === "/models/index.json") { res.writeHead(200, { "content-type": "application/json" }); res.end(JSON.stringify({ models: ["clash.glb"] })); return; }
    if (path === "/models/clash.glb") { res.writeHead(200, { "content-type": "model/gltf-binary", "content-length": glbBytes.length }); res.end(glbBytes); return; }
    const f = join(dist, path === "/" ? "index.html" : path);
    if (!f.startsWith(dist) || !existsSync(f) || !statSync(f).isFile()) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
    res.end(readFileSync(f));
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const browser = await chromium.launch();
  try {
    const page = await (await browser.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1 })).newPage();
    // Grey (materials off) so the two lit parts stand out; no tracks fitting needed beyond what the app does.
    await page.goto(`http://127.0.0.1:${server.address().port}/?model=clash.glb&materials=off&rpm=0`);
    await page.waitForFunction(() => window.__windmill?.stats?.frames > 5, null, { timeout: 120000 });
    await page.evaluate(() => { document.body.classList.add("clean"); });
    for (const [i, c] of clashes.entries()) {
      await page.evaluate((c) => {
        const W = window.__windmill;
        W.pose(c.state ?? { sailDeg: 0, capYawDeg: 0 });
        W.showClash(c.a, c.b, c.at);
      }, c);
      await page.waitForTimeout(250);
      const name = `${String(i + 1).padStart(2, "0")}-${c.a}__${c.b}.png`.replace(/[^a-z0-9._-]/gi, "_");
      await page.screenshot({ path: join(out, name) });
    }
  } finally {
    await browser.close();
    server.close();
  }
}
