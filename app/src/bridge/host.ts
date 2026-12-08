import { tickHz } from "../sim/sim.ts";
import { loadWeather } from "../sim/weather.ts";
import { WorkerMill } from "./session.ts";
import { speedFactors } from "./protocol.ts";
import type { CommandResult, Reply, Request, SpeedFactor } from "./protocol.ts";

const maxCatchupS = .125;
const maxReplayTicks = tickHz * 60;

/** The dedicated worker owns the clock. Timer jitter changes publication time, never the physics step. */
export function workerHost(send: (reply: Reply) => void) {
  let session: WorkerMill | undefined;
  let initializing = false, disposed = false, paused = true;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let nextDisplayMs = 0;
  let hz: 30 | 60 = 60, generation = 0, sequence = 0;
  let lastWall = 0, fraction = 0, simulatedS = 0, computeMs = 0, droppedWallS = 0;
  /** Simulated seconds per wall second: the visitor's choice. A device that can't keep up drops the excess (droppedWallS). */
  let speed: SpeedFactor = 1;

  function advance(ticks: number) {
    if (!ticks) return;
    const start = performance.now();
    session!.advance(ticks);
    computeMs += performance.now() - start;
    simulatedS += ticks / tickHz;
  }

  function settle() {
    if (paused) return;
    const now = performance.now();
    const wall = Math.max(0, (now - lastWall) / 1000);
    lastWall = now;
    const elapsed = Math.min(maxCatchupS, wall);
    droppedWallS += wall - elapsed;
    fraction += elapsed * tickHz * speed;
    const ticks = Math.floor(fraction + 1e-10);
    fraction -= ticks;
    advance(ticks);
  }

  function publish() {
    const start = performance.now();
    const frame = session!.frame(++sequence, paused, { simulatedS, computeMs, droppedWallS }, speed);
    frame.timing.computeMs += performance.now() - start;
    send({ type: "frame", frame });
    simulatedS = computeMs = droppedWallS = 0;
  }

  function scheduleDisplay() {
    timer = setTimeout(() => {
      if (paused || disposed) return;
      settle(); publish();
      // WebKit can coalesce timers by several milliseconds. Anchor to the original
      // cadence and skip expired deadlines after suspension instead of bursting frames.
      const period = 1000 / hz;
      const lateMs = Math.max(0, performance.now() - nextDisplayMs);
      nextDisplayMs += period * (1 + Math.floor(lateMs / period));
      scheduleDisplay();
    }, Math.max(0, nextDisplayMs - performance.now()));
  }

  function setPaused(value: boolean) {
    if (value === paused) return;
    paused = value;
    clearTimeout(timer); timer = undefined;
    if (!paused) {
      lastWall = performance.now();
      nextDisplayMs = lastWall + 1000 / hz;
      scheduleDisplay();
    }
  }

  async function receive({ id, command }: Request) {
    try {
      let result: CommandResult = { accepted: true };
      let immediate = false;
      if (command.type === "init") {
        if (session || initializing) throw new Error("worker already initialized");
        initializing = true;
        try {
          hz = command.options.displayHz ?? 60;
          if (hz !== 30 && hz !== 60) throw new RangeError("displayHz must be 30 or 60");
          const weather = await loadWeather(command.options.weather);
          if (disposed) return;
          session = new WorkerMill(command.options, weather);
          setPaused(command.options.paused ?? false);
          immediate = true;
        } finally { initializing = false; }
      } else {
        if (!session) throw new Error("initialize the worker first");
        settle();
        switch (command.type) {
          case "weather": {
            const version = ++generation;
            const weather = await loadWeather(command.weather);
            if (disposed) return;
            if (version === generation) { settle(); session.setWeather(weather); }
            else result = { accepted: false, reason: "superseded-weather" };
            break;
          }
          case "speed":
            if (!speedFactors.includes(command.factor)) throw new RangeError(`speed must be one of ${speedFactors.join(", ")}`);
            speed = command.factor; immediate = true; break;
          case "pause": setPaused(true); immediate = true; break;
          case "resume": setPaused(false); immediate = true; break;
          case "step":
            if (!paused) throw new Error("deterministic step requires a paused clock");
            if (!Number.isSafeInteger(command.ticks) || command.ticks < 0 || command.ticks > maxReplayTicks)
              throw new RangeError("step requires 0–14400 whole ticks");
            advance(command.ticks); break;
          default: result = session.control(command);
        }
      }
      if (paused || immediate) publish();
      send({ type: "ack", id, result });
    } catch (error) {
      send({ type: "error", id, message: error instanceof Error ? error.message : String(error) });
    }
  }

  return { receive, dispose() { disposed = true; clearTimeout(timer); } };
}
