# Running the mill in a worker

The browser entry is [client.ts](client.ts). Create one `MillClient` per mill and close it when the page tears down. The constructor starts a dedicated module worker. Its default is Tour with live weather and 60 Hz publications. The mechanical clock runs at 240 Hz. The worker can publish at 30 Hz for a phone while the renderer interpolates poses on its own animation clock.

```ts
const client = new MillClient({ mode: "miller", displayHz: 30 });
client.onerror = showWorkerError;
const unsubscribe = client.onFrame(frame => {
  showTelemetry(frame);
  for (const event of frame.events) handleMillEvent(event);
});
await client.ready;

function draw(nowMs: number) {
  const pose = client.poses.sample(nowMs); // performance.now() or the RAF timestamp
  if (pose) drawMill(pose.angles, pose.chiselHeightM);
}

const result = await client.send({ type: "next-sail" });
if (!result.accepted) showStageState(client.poses.latest?.mill.stage);

unsubscribe();
client.close();
```

See [protocol.ts](protocol.ts) for the command and frame types. Startup commands wait for initialization. The initial frame arrives before `ready` resolves. Commands return acknowledgements, including refused stage moves and the product from a sieve or chip transfer. Pause, resume, Tour/Miller switches and weather changes preserve the same drive and material batches. Close rejects outstanding requests. For a deterministic advance, pause and send `{ type: "step", ticks: 240 }` for one simulated second.

Each frame contains the mill reading, shaft angles, bed histograms and colour, tub contents, weather, Tour decision and the events since the last publication. Consume events once in `onFrame`. Render moving parts with `poses.sample()`, which blends two consecutive frames by unwrapped angle and chisel height and holds the last pose if the worker falls behind. A pause, resume or discontinuity resets interpolation. A foreground stall can advance at most 125 ms of wall time per catch-up. The frame reports the discarded time in `timing.droppedWallS`.

## WebKit measurements

Two production-build checks ran on an **Apple M5 Ultra, macOS 27.2.1, WebKit 26.6**, at a 390 × 844 CSS-pixel touch viewport and 3× scale. Each mode started with 12 kg in each runner bed and 12 kg in the chopping tub, a steady 9 m/s east wind and both pairs and the chisels engaged. After eight simulated seconds of warm-up, each check advanced 16 simulated seconds at one acknowledged request and one delivered snapshot per display interval.

| Mode | Snapshots per run | Worker compute (ms/s) | End to end (ms/s) | Live publication rate |
|---|---:|---:|---:|---:|
| Miller, 60 Hz | 960 | 2.31–2.44 | 5.94 | 59.8 Hz |
| Tour, 30 Hz | 480 | 1.69–2.31 | 3.88–4.13 | 29.8–29.9 Hz |

Units are milliseconds per simulated second. End-to-end time includes stepping the coupled drive and beds, building and cloning snapshots, both message queues, receipt on the main thread and reading the pose. Each trial delivered every snapshot, did grinding work on both spindles and cut wood. Miller produced 11 sail passes and 20 chisel strikes. Tour produced seven passes and 11 strikes. The measured 95th-percentile round trip was 1 ms in both modes. In a separate two-second real-time run per mode the browser rendered interpolated poses with zero discarded wall time.

The smoke gate allows 250 ms end to end per simulated second on the desktop proxy, reserving fourfold real-time headroom. These timings cover the worker bridge. Performance with the renderer on a physical iPhone remains unmeasured.

Run both checks from the repository root.

```sh
node --test 'app/src/bridge/*.test.ts'
python3 ../pipelines/lyric-video/tools/gpu.py run --who the simulation work \
  --label "windmill WP-12 WebKit worker budget" --kind parallel --est 2 --mac \
  -- node app/src/bridge/webkit-smoke.mjs
```

The smoke builds the client and separate worker into memory using Vite, serves them temporarily on loopback, and launches the project's quiet WebKit wrapper. It prints both timing trials and closes the browser and server.
