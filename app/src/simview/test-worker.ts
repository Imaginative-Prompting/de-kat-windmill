import { Worker } from "node:worker_threads";
import { MillClient } from "../bridge/client.ts";
import type { BridgeOptions, Reply, Request } from "../bridge/protocol.ts";
import { chalkPair } from "../sim/drive.ts";

/** Exercise the browser client's transport against the production Node worker entry. */
class ThreadPort extends EventTarget {
  private thread = new Worker(new URL("../bridge/node-worker.ts", import.meta.url));
  constructor() {
    super();
    this.thread.on("message", (data: Reply) => this.dispatchEvent(new MessageEvent("message", { data })));
    this.thread.on("error", error => this.dispatchEvent(Object.assign(new Event("error"), { message: error.message })));
  }
  postMessage(request: Request) { this.thread.postMessage(request); }
  terminate() { void this.thread.terminate(); }
}

export function workerClient(options: BridgeOptions = {}) {
  return new MillClient({ paused: true, mode: "miller",
    weather: { mode: "manual", manual: { speed10: 9, fromDeg: 90, gusts: [], turbulence: 0, meanderDeg: 0 } },
    mill: { initialRpm: 7, headingDeg: 90, brakeRope: 1, chopping: true, engaged: { n: chalkPair === "n", s: chalkPair === "s" } },
    ...options }, new ThreadPort());
}
