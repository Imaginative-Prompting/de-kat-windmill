// Build the renderer by itself so the measured JS floor is the actual code used to paint the packet.
import { build } from "vite";
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipBody } from "../../tools/serve/encoding.mjs";
const output=resolve(process.argv[2]);
const root=fileURLToPath(new URL("../",import.meta.url));
await build({root,configFile:false,publicDir:false,
  build:{outDir:output,emptyOutDir:false,copyPublicDir:false,minify:true,lib:{entry:join(root,"tools/opening-runtime.mjs"),formats:["es"],fileName:()=>"opening.mjs"}}});
const code=readFileSync(join(output,"opening.mjs"));
const html=`<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>De Kat opening proof</title><style>html,body,canvas{margin:0;width:100%;height:100%;overflow:hidden;display:block}canvas{touch-action:none}</style>
<script>const packet=fetch("./scene.bin").then(r=>{if(!r.ok)throw Error("Opening unavailable");return r.arrayBuffer()})</script>
<canvas id="view"></canvas><script type="module">import {openPacket} from "./opening.mjs";
try{const scene=await openPacket(document.querySelector("canvas"),await packet);window.__windmillOpening=scene}
catch(error){document.body.dataset.failure=error.message;throw error}</script></html>`;
mkdirSync(output,{recursive:true});writeFileSync(join(output,"index.html"),html);
console.log(JSON.stringify({jsBytes:code.length,jsWire:gzipBody(code).length,htmlWire:gzipBody(Buffer.from(html)).length,files:readdirSync(output)}));
