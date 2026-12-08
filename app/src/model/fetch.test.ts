// node --test src/model/fetch.test.ts: the loader against a real local server that fails the ways a slow link can.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { LoadError, fetchBytes, fetchJson } from "./fetch.ts";

const body = Buffer.alloc(200_000, 7);

async function serve(handler: (n: number, res: import("node:http").ServerResponse) => void) {
  let n = 0;
  const server = createServer((_req, res) => handler(++n, res));
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/models/mill-grey.glb`;
  return { url, close: () => new Promise<void>((r) => { server.closeAllConnections(); server.close(() => r()); }) };
}

test("retries a 503 and succeeds, reporting progress in bytes of the total", async () => {
  const s = await serve((n, res) => {
    if (n < 3) { res.writeHead(503, "Service Unavailable"); res.end(); return; }
    res.writeHead(200, { "content-length": body.length });
    res.end(body);
  });
  const retries: string[] = [];
  let last = { loaded: 0, total: 0 as number | null };
  const buf = await fetchBytes(s.url, { backoffMs: [10, 10], onRetry: (e) => retries.push(e.message), onProgress: (p) => (last = p) });
  await s.close();
  assert.equal(buf.byteLength, body.length);
  assert.equal(retries.length, 2);
  assert.match(retries[0], /models\/mill-grey\.glb: HTTP 503 Service Unavailable \(attempt 1 of 3\)/);
  assert.equal(last.loaded, body.length);
  assert.equal(last.total, body.length);
});

test("a connection dropped mid-body says so, with how far it got, and the attempt", async () => {
  const s = await serve((_n, res) => {
    res.writeHead(200, { "content-length": body.length });
    res.write(body.subarray(0, 50_000));
    setTimeout(() => res.destroy(), 20);
  });
  await assert.rejects(fetchBytes(s.url, { backoffMs: [5, 5] }), (e: unknown) => {
    assert.ok(e instanceof LoadError);
    assert.equal(e.attempt, 3);
    assert.match(e.message, /mill-grey\.glb: (connection dropped after \d+ kB of 200 kB|body cut short: \d+ kB of 200 kB).*\(attempt 3 of 3\)/);
    return true;
  });
  await s.close();
});

test("nothing listening: a network error that names the URL", async () => {
  const s = await serve((_n, res) => res.end());
  const url = s.url;
  await s.close();
  await assert.rejects(fetchBytes(url, { tries: 2, backoffMs: [5] }), (e: unknown) => {
    assert.ok(e instanceof LoadError);
    assert.match(e.message, /^Couldn't load http:\/\/127\.0\.0\.1:\d+\/models\/mill-grey\.glb: network error: .+ \(attempt 2 of 2\)$/);
    return true;
  });
});

test("bundle reads have independent JSON values and absent or failed bundles fall back to the URL", async () => {
  const server = await serve((_n, res) => res.end(JSON.stringify({ value: ["network"] })));
  const url = server.url;
  const received = () => fetchJson<{value:string[]}>(url);
  try {
    // A checkout without an HTML production bundle.
    assert.deepEqual(await received(), { value: ["network"] });
    let script: {metadata:Promise<unknown>} | null = null;
    Object.defineProperty(globalThis, "document", {configurable:true, value:{querySelector:() => script}});
    assert.deepEqual(await received(), { value: ["network"] });
    script = { metadata:Promise.resolve({ [url]:{ value:["bundled"] } }) };
    (await received()).value.push("mutated");
    assert.deepEqual(await received(), {value:["bundled"]});
    script = {metadata:Promise.resolve({})};
    assert.deepEqual(await received(), {value:["network"]});
    script = {metadata:Promise.reject(new Error("network failure"))};
    assert.deepEqual(await received(), {value:["network"]});
  } finally {
    Reflect.deleteProperty(globalThis, "document");
    await server.close();
  }
});
