// UI entry point. Runtime imports on the main thread are limited to presentation code.
import { PoseBuffer } from "./interpolate.ts";
import type { BridgeOptions, Command, CommandResult, Frame, Reply, Request } from "./protocol.ts";

interface WorkerPort extends EventTarget {
  postMessage(message: Request): void;
  terminate(): void;
}
type Controls = Exclude<Command, { type: "init" }>;
type Pending = { resolve: (value: CommandResult) => void; reject: (error: Error) => void };

export class MillClient {
  readonly ready: Promise<Frame>;
  readonly poses = new PoseBuffer();
  onerror?: (error: Error) => void;
  private readonly worker: WorkerPort;
  private readonly listeners = new Set<(frame: Frame) => void>();
  private readonly pending = new Map<number, Pending>();
  private serial = 0;
  private closed?: Error;

  constructor(options: BridgeOptions = {}, worker: WorkerPort =
    new Worker(new URL("./worker.ts", import.meta.url), { type: "module", name: "de-kat-simulation" })) {
    this.worker = worker;
    worker.addEventListener("message", this.receive);
    worker.addEventListener("error", this.fail);
    worker.addEventListener("messageerror", this.fail);
    this.ready = this.request({ type: "init", options }).then(() => {
      const first = this.poses.latest;
      if (!first) throw new Error("worker initialized without a frame");
      return first;
    }).catch((error: Error) => { this.stop(error); throw error; });
  }

  /** Fires once per new publication, including its events. Read poses.latest for the current frame. */
  onFrame(listener: (frame: Frame) => void) {
    if (this.closed) throw this.closed;
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  }

  async send(command: Controls) {
    await this.ready;
    return this.request(command);
  }

  close() { this.stop(new Error("mill worker closed")); }

  private request(command: Command): Promise<CommandResult> {
    if (this.closed) return Promise.reject(this.closed);
    const id = ++this.serial;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      try { this.worker.postMessage({ id, command }); }
      catch (error) { this.pending.delete(id); reject(error); }
    });
  }

  private receive = (event: Event) => {
    const message = (event as MessageEvent<Reply>).data;
    if (message.type === "frame") {
      if (this.poses.push(message.frame)) for (const listener of this.listeners) listener(message.frame);
      return;
    }
    const call = this.pending.get(message.id);
    if (!call) return;
    this.pending.delete(message.id);
    if (message.type === "error") call.reject(new Error(message.message));
    else call.resolve(message.result);
  };

  private fail = (event: Event) => {
    const error = new Error((event as ErrorEvent).message || "mill worker message could not be delivered");
    this.stop(error);
    this.onerror?.(error);
  };

  private stop(error: Error) {
    if (this.closed) return;
    this.closed = error;
    this.worker.removeEventListener("message", this.receive);
    this.worker.removeEventListener("error", this.fail);
    this.worker.removeEventListener("messageerror", this.fail);
    this.worker.terminate();
    for (const call of this.pending.values()) call.reject(error);
    this.pending.clear();
    this.listeners.clear();
  }
}
