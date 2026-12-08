// Browser entry point. The UI imports the client, never the simulation implementation.
import { workerHost } from "./host.ts";
import type { Request } from "./protocol.ts";

const host = workerHost(reply => self.postMessage(reply));
self.onmessage = (event: MessageEvent<Request>) => { void host.receive(event.data); };
