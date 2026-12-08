// The private asset binding serves the page, its immutable opening and all later refinements.
function varied(response) {
  const headers = new Headers(response.headers);
  const vary = (headers.get("Vary") ?? "").toLowerCase().split(",").map(s => s.trim());
  if (!vary.includes("*") && !vary.includes("accept-encoding")) headers.append("Vary", "Accept-Encoding");
  return headers;
}
function preference(request, coding) {
  const accepted = request.cf?.clientAcceptEncoding ?? request.headers.get("Accept-Encoding") ?? "";
  const q = new Map(accepted.toLowerCase().split(",").map(item => {
    const [name, quality = "q=1"] = item.trim().split(/\s*;\s*/);
    return [name, Number(quality.replace(/^q=/, ""))];
  }));
  return q.get(coding) ?? q.get("*") ?? 0;
}
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/lab.html") {
      url.pathname = "/lab";
      return env.ASSETS.fetch(new Request(url, request));
    }
    const binary = /\.(?:glb|bin)$/.test(url.pathname);
    if (!binary || !["GET","HEAD"].includes(request.method)) return env.ASSETS.fetch(request);
    const whole = !request.headers.has("Range");
    const gzip = preference(request, "gzip"), br = preference(request, "br");
    const packet = /^\/openings\/[0-9a-f]{64}\/[\w-]+\/scene-[0-9a-f]{20}\.bin$/.test(url.pathname);
    // The models have a sidecar too (app/tools/br-sidecars.mjs). Their names carry no hash: they revalidate.
    const model = /^\/models\/(?:[\w-]+\/)*[\w.-]+\.glb$/.test(url.pathname);
    if ((packet || model) && whole && br > 0 && br >= gzip) {
      const sidecar = new URL(url);
      sidecar.pathname += ".br";
      const source = new Request(sidecar,request);
      source.headers.set("Accept-Encoding","identity");
      const response = await env.ASSETS.fetch(source);
      if ([200,304].includes(response.status) && !response.headers.has("Content-Encoding")) {
        const headers = varied(response);
        headers.set("Content-Type",packet?"application/octet-stream":"model/gltf-binary");
        headers.set("Content-Encoding","br");
        headers.set("Cache-Control",packet?"public, max-age=31536000, immutable":"no-cache");
        return new Response(response.body,{status:response.status,headers,encodeBody:"manual"});
      }
      await response.body?.cancel();
    }
    const response = await env.ASSETS.fetch(request);
    const headers = varied(response);
    if (response.status !== 200 || response.headers.has("Content-Encoding") || gzip <= 0 || !whole) {
      return new Response(response.body,{status:response.status,headers,encodeBody:"manual"});
    }
    headers.delete("Content-Length");
    headers.set("Content-Encoding","gzip");
    const etag = headers.get("ETag");
    if (etag && !etag.startsWith("W/")) headers.set("ETag","W/"+etag);
    return new Response(response.body?.pipeThrough(new CompressionStream("gzip")) ?? null, {
      status:response.status, headers, encodeBody:"manual"
    });
  }
};
