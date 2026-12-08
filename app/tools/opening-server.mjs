// Loopback fixture for opening comparisons. Optional URL aliases serve a generated trial next to an immutable release.
import { createServer } from "node:http";
import { createReadStream, statSync } from "node:fs";
import { extname, resolve, sep } from "node:path";

export async function openingServer(dist, aliases = {}) {
  const root = resolve(dist);
  const mime = {".html":"text/html",".js":"text/javascript",".mjs":"text/javascript",".css":"text/css",".json":"application/json",".wasm":"application/wasm"};
  const server = createServer((req,res) => {
    let path;
    try { path=decodeURIComponent(new URL(req.url,"http://localhost").pathname); } catch { res.writeHead(400).end(); return; }
    const alias=Object.hasOwn(aliases,path) ? aliases[path] : undefined;
    const file=alias ?? resolve(root,"."+(path==="/" ? "/index.html" : path));
    if ((!alias && !file.startsWith(root+sep)) || !statSync(file,{throwIfNoEntry:false})?.isFile()) { res.writeHead(404).end(); return; }
    res.writeHead(200,{"content-type":mime[extname(file)]??"application/octet-stream"});createReadStream(file).on("error",()=>res.destroy()).pipe(res);
  });
  await new Promise(ok=>server.listen(0,"127.0.0.1",ok));
  return server;
}
