// Capture canonical material bindings and world transforms at each fitted track start.
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { quietBrowser } from "../../tools/channel.mjs";
import { openingServer } from "./opening-server.mjs";

const [source, output, only] = process.argv.slice(2);
const dist = resolve(source), tracks = JSON.parse(readFileSync(join(dist, "models/mill-grey.tracks.json")));
const modelSha256 = createHash("sha256").update(readFileSync(join(dist, "models/mill-grey.glb"))).digest("hex");
if (modelSha256 !== tracks.sha256) throw new Error("Stale fitted tracks");
const folder = join(resolve(output), modelSha256);
mkdirSync(folder, {recursive:true});
const server = await openingServer(dist, {"/__recipe.mjs":fileURLToPath(new URL("./opening-recipe.mjs",import.meta.url))});
const browser = await (await quietBrowser()).webkit.launch();
try {
  const page = await browser.newPage({viewport:{width:390,height:844},deviceScaleFactor:3,isMobile:true,hasTouch:true});
  await page.goto(`http://127.0.0.1:${server.address().port}/?track=water&rpm=0&sim=off&sound=off`);
  await page.waitForFunction(() => window.__windmill?.loading?.allReady(), null, {timeout:180000});
  for (const {id} of tracks.tracks.filter(t=>!only || only.split(",").includes(t.id))) {
    const recipe = await page.evaluate(async id => {
      const W=window.__windmill, T=W.tour;
      if (W.library.status.failed.length || W.baked()?.status.failed.length) throw new Error("Incomplete canonical scene");
      W.pose({sailDeg:0,capYawDeg:-101});
      W.wind.time.value=0;
      W.setTrack(id,true);
      T.idleSeconds=1e9; T.idle=0; T.s.set((T.track.start??0)*T.length);
      T.yaw.set(0); T.pitch.set(0); T.fov.set(T.track.fovDefault??T.track.fov[1]);
      W.highlighter.clear();
      // The camera, exposure, shafts and current probe volume are selected in the frame loop.
      await new Promise(done=>setTimeout(done,1200));
      W.eye?.()?.snap();
      if(W.outdoor?.auto)W.outdoor.apply(W.outdoor.target);
      const {openingRecipe}=await import("/__recipe.mjs");
      return openingRecipe(W);
    }, id);
    if (!recipe.area || !Object.keys(recipe.live).length || !Object.keys(recipe.bake).length) throw new Error("Incomplete recipe for "+id);
    writeFileSync(join(folder,id+".json"),JSON.stringify({track:id,modelSha256,recipe})+"\n");
    console.log(id,recipe.area);
  }
} finally {
  await browser.close();
  server.close();
}
