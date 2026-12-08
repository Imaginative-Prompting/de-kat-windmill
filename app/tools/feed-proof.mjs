// node tools/feed-proof.mjs <dist> <out-dir> : WP-32's proof stills, a phone (WebKit 390x844 @2x) on the filmed morning
// at 11:47 (sound off), real taps; each part on a fresh page so the wind is the one it was filmed in. The open pair in Tour:
// the sheet, the close look, a shovelful of chalk falling and landed, grinding at x10, swept and sieved into the bag; the
// Red Room in Tour refused. The Red Room in Miller mode: yellow ochre on the red batch refused, red ochre in, grinding
// with its red dust, a bag of red ochre. The kapperij in Miller mode: chisels in gear, logwood in, chopping at x10, chips
// to the Red Room refused. Writes <step>.png, proof.json (each step's state: masses, colours, dust, the bag's d50/d90)
// and sheet.png.
import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { execFileSync } from "node:child_process";
import { quietBrowser } from "../../tools/channel.mjs";

const [distArg, outArg] = process.argv.slice(2);
if (!distArg || !outArg) { console.error("usage: node tools/feed-proof.mjs <dist> <out-dir>"); process.exit(2); }
const dist = resolve(distArg), out = resolve(outArg);
mkdirSync(out, { recursive: true });
const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
const srv = createServer((q, r) => {
  const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html"));
  if (!existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" }); r.end(readFileSync(f));
});
await new Promise((ok) => srv.listen(0, "127.0.0.1", ok));
const { webkit } = await quietBrowser();
const browser = await webkit.launch();
const errors = [];
let page;
const steps = [];
const state = () => page.evaluate(() => {
  const W = window.__windmill, F = W.feed(), f = W.sim().client.poses.latest, s = F.station;
  const bed = s === "n" || s === "s" ? f.beds[s] : null, bag = F.material ? f.bags[F.material] : null;
  const dust = s === "n" || s === "s" ? (f.scene?.dust?.[s] ?? []).reduce((a, d) => a + d.kgPerSecond, 0) : 0;
  return { station: s, material: F.material, message: F.lastMessage, mode: f.mode, speed: f.speed, rpm: +f.mill.rpm.toFixed(2),
    bedKg: bed ? +bed.bedKg.toFixed(3) : null, passingKg: bed ? +bed.passingKg.toFixed(3) : null, bedColour: bed?.colour ?? null, dustMgS: +(dust * 1e6).toFixed(2),
    bag: bag ? { kg: +bag.kg.toFixed(3), d50um: bag.d50M ? Math.round(bag.d50M * 1e6) : null, d90um: bag.d90M ? Math.round(bag.d90M * 1e6) : null, colour: bag.colour, fedKg: +bag.fedKg.toFixed(3) } : null,
    tub: s === "tub" ? { blocksKg: +f.tub.tubKg.toFixed(3), chipKg: +f.tub.chipKg.toFixed(3), chopping: f.machinery.chopping } : null };
});
const shot = async (id, caption) => {
  await page.screenshot({ path: join(out, `${id}.png`) });
  const s = await state();
  s.sheetShare = await page.evaluate(() => { const p = document.getElementById("feed"); return p.hidden ? 0 : +((innerHeight - p.getBoundingClientRect().top) / innerHeight).toFixed(2); });
  steps.push({ id, caption, ...s });
  console.log(id, JSON.stringify(s));
};
const tap = (sel) => page.tap(sel);
const wait = (ms) => page.waitForTimeout(ms);
/** A fresh page on the filmed morning at 11:47 (the IMG_2036: the wind it was filmed in), on a track, the sheet open. */
const fresh = async (track) => {
  if (page) await page.context().close();
  page = await (await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true })).newPage();
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await page.goto(`http://127.0.0.1:${srv.address().port}/?weather=filmed&time=11:47&track=${track}&sound=off`);
  await page.waitForFunction(() => window.__windmill?.library?.status?.fullDetailAt != null && window.__windmill.feed?.() && (window.__windmill?.loading?.phase ?? "ready") === "ready", null, { timeout: 180000 });
  await wait(9000); // past the arrival caption
  await tap("#feed-btn"); await wait(600);
};
/** Take the controls: this station in gear and nothing else (the 11:47 wind carries one job), the brake off. */
const beTheMiller = async () => {
  await tap(".feed-mode .act"); await wait(900);
  await tap(".feed-mode .act:nth-child(1)"); await wait(900);
  const only = await page.evaluate(() => [...document.querySelectorAll(".feed-mode .act")].findIndex((b) => /Only this/.test(b.textContent)));
  if (only >= 0) { await tap(`.feed-mode .act:nth-child(${only + 1})`); await wait(900); }
  if ((await page.evaluate(() => window.__windmill.sim().client.poses.latest.mill.brake.lift)) < 1) { await tap(".feed-mode .act:nth-child(2)"); await wait(900); }
};

// 1. The open pair, in Tour: the virtual miller has it in gear.
await fresh("runners-open");
await shot("01-open", "Open chalk stones: the Feed sheet");
await tap('[data-feed="watch"]'); await wait(1500); await shot("02-watch", "Watch the stones: a close look at the bed");
await tap(".feed-actions .act.primary"); await wait(120); await shot("03-falling", "A shovelful of chalk falling where the view looks");
await wait(1000); await shot("04-landed", "Landed by the curb");
await tap('[data-speed="10"]'); await wait(12000); await shot("05-grinding", "Grinding at x10 (the badge says so)");
await tap(".feed-actions .act:nth-child(2)"); await wait(800);
await tap(".feed-actions .act:nth-child(3)"); await wait(1200);
await tap("[data-feed-more]"); await wait(400); await shot("06-bag", "Swept, sieved: the bag's colour and fineness (Details)");
await tap("[data-feed-more]");
await tap('[data-speed="1"]');
await page.evaluate(() => window.__windmill.setTrack("red-room", true)); await wait(2500);
if (await page.evaluate(() => document.getElementById("feed").hidden)) await tap("#feed-btn");
await wait(400);
await tap(".feed-actions .act.primary"); await wait(1000); await shot("07-refused", "The Red Room in Tour: refused in the miller's words");

// 2. The Red Room in Miller mode: another colour while red ochre is on the bed is refused; red ochre grinds, red dust.
await fresh("red-room");
await beTheMiller();
await tap('[data-material="yellow-ochre"]'); await wait(300);
await tap(".feed-actions .act.primary"); await wait(900); await shot("08-batch-refused", "Yellow ochre on the red batch: finish the batch first");
await tap('[data-material="red-ochre"]'); await wait(300);
await tap('[data-feed="watch"]'); await wait(1500);
await tap(".feed-actions .act.primary"); await wait(1100); await shot("09-red-landed", "Red ochre in, the Red Room's stones in gear");
await tap('[data-speed="10"]'); await wait(10000); await shot("10-red-grinding", "Grinding red ochre: red dust at the runners");
await tap(".feed-actions .act:nth-child(3)"); await wait(1200);
await tap("[data-feed-more]"); await wait(400); await shot("11-red-bag", "Sieved: a bag of red ochre (Details)");
await tap("[data-feed-more]");
await tap('[data-speed="1"]');

// 3. The kapperij in Miller mode: chisels in gear, logwood in, chopping, chips on the tub's floor.
await fresh("kapperij");
await tap('[data-feed="watch"]'); await wait(1500);
await beTheMiller();
for (let i = 0; i < 3; i++) { await tap(".feed-actions .act.primary"); await wait(250); }
await wait(150); await shot("12-tub", "The kapperij: chisels in gear, logwood in");
await tap('[data-speed="10"]'); await wait(8000); await shot("13-chopping", "Chopping at x10: chips on the tub's floor");
await tap(".feed-actions .act:nth-child(2)"); await wait(900); await shot("14-chips-refused", "Chips to the Red Room: refused (its pair isn't in gear)");
await tap('[data-speed="1"]');
writeFileSync(join(out, "proof.json"), JSON.stringify({ errors, steps }, null, 1) + "\n");
console.log("errors", errors.length, errors.slice(0, 3).join(" | "));
await browser.close(); srv.close();
// The sheet: the stills in a row of five, two rows.
execFileSync("python3", ["-c", `
import json, sys
from PIL import Image, ImageDraw
out = sys.argv[1]
steps = json.load(open(out + "/proof.json"))["steps"]
w, h = 390, 844
cols = 7
rows = (len(steps) + cols - 1) // cols
sheet = Image.new("RGB", (cols * (w + 10), rows * (h + 40)), (20, 20, 20))
d = ImageDraw.Draw(sheet)
for i, s in enumerate(steps):
    im = Image.open(f"{out}/{s['id']}.png").convert("RGB").resize((w, h))
    x, y = (i % cols) * (w + 10), (i // cols) * (h + 40)
    sheet.paste(im, (x, y + 36))
    d.text((x + 4, y + 4), s["id"] + "  " + s["caption"][:58], fill=(255, 255, 255))
sheet.save(out + "/sheet.png")
print(out + "/sheet.png")
`, out], { stdio: "inherit" });
process.exit(errors.length ? 1 : 0);
