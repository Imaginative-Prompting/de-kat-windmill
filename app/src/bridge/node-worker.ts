// worker_threads supplies a MessagePort in place of a DedicatedWorkerGlobalScope.
import { parentPort } from "node:worker_threads";
import { workerHost } from "./host.ts";
import type { Request } from "./protocol.ts";

if (!parentPort) throw new Error("launch this entry with worker_threads.Worker");
const port = parentPort;
const host = workerHost(reply => port.postMessage(reply));
port.on("message", (message: Request) => { void host.receive(message); });
port.on("close", host.dispose);
