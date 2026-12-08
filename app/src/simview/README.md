# Driving the 3D mill

In `src/main.ts`, import the adapter. After the `Rig` is built and the camera tracks are fitted, replace the initial speed-slider and cap-posing block with these lines.

```ts
import { SimView } from "./simview/index.ts";

const sim = SimView.open(rig);
await sim.client.ready;
sim.render();
```

`open` starts one scene-enabled worker in Tour mode with live wind and the loaded model's chisel cam profiles. To open on the filmed morning, pass `{ weather: { mode: "replay-2026-11-30" } }` as the second argument. To reuse an existing worker, create its `MillClient` with `{ scene: true }` and pass it to `new SimView(rig, client)`. The view owns that client. Call `sim.close()` when disposing the scene.

In the existing `frame(now)`, replace `if (!frozen) rig.update(dt);` with the following. Keep this before camera placement and rendering so cap-relative tracks follow the pose.

```ts
const scene = frozen ? null : sim.render(now);
```

The call applies the interpolated windshaft, cap, shafts, independently moving spindles, rolling runners and chisel heights to the rig. Attached gears inherit their parent's transform once. `rig.drive.rpm` and `rig.heading` now read the displayed speed and heading. Remove the old target-rpm and target-cap-yaw UI reads and setters. Individual shaft speeds, including a disconnected pair, are in `scene.frame.mill.shafts[id].omega` (rad/s).

## Scene data

| Read from `scene` | Use in the renderer |
| --- | --- |
| `pose` | Display time in seconds, rpm, unwrapped part angles in radians and chisel heights in metres above rest. |
| `events` | Consume once per draw. A `sail-pass` gives the sail number and signed direction. A `chisel-strike` gives the chisel id and count. A `chip-spray` gives the same chisel id, its strike number, and the chips to launch at that edge. Chip velocities are glTF +Y-up m/s. Events wait for the displayed pose to reach their simulation time. |
| `maps?.n`, `maps?.s` | Polar pigment surfaces for the open and Red Room beds. Upload when the map reference changes. Each has a 120 × 30 `heightM` float array and sRGB `rgba` bytes. Row zero is the inner radius, U wraps in the spindle direction. Alpha zero exposes the bed stone. Maps refresh at 4 Hz during running and after material commands. |
| `dust?.n`, `dust?.s` | Two contact samples per bed, numbered 1 and 2. At the matching runner, integrate `kgPerSecond` over elapsed **simulation** time and use its pigment colour. A repeated parked draw advances zero seconds. |
| `frame` | Latest authoritative publication. The rope's effective lift (0–1) is `frame.mill.brake.lift`, including the hook and stage creep. Each pair's engagement is `frame.machinery.engaged.n` or `.s`. Cloth, winding, stage position, Tour decision and weather are also available. |

## Tour controls

Send `sim.control(command)` from the control's event handler. It returns the worker's `{ accepted, reason?, product?, transfer? }`. Use the published frame for control state. Sim mode is independent of the tour/free **camera** switch.

```ts
await sim.control({ type: "mode", mode: "miller" });
const result = await sim.control({ type: "controls", controls: { headingDeg: 191 } });
// From the feed UI, add a measured charge to the worker's current north-bed batch.
await sim.control({ type: "feed", target: "n", kg: 2 });
```

| UI action | Command |
| --- | --- |
| Virtual miller / manual miller | `mode` with `"tour"` or `"miller"` |
| Wind source | `weather` with `weather.mode` set to `"live"`, `"replay-2026-11-30"` or `"manual"` and the optional slider values in `weather.manual` |
| Cap | `controls` with `headingDeg`, or `wind-cap`, `winding-effort`, `rehook`, `secure-cap` |
| Cloth at the stage | `cloth` with `sail` and `setting`, `next-sail`, `cancel-sail` |
| Brake and pawl | `lift-rope` (optional fractional `lift`), `hook-rope`, `unhook-rope`, `release-rope`, `pawl` with `engaged` |
| Pairs and chopping tub | `controls` with `controls.engaged: { n, s }` and/or `controls.chopping` |
| Feed, sieve, move chips | `feed` with `target`, `kg` and optional `sizeM`; `clear` with `pair` and `meshM`; `transfer-chips` with a matching wood `pair` |
| Pause the worker clock | `pause`, `resume` |

The existing EN/NL UI copy can interpret refusals with `millerRefusal(command, result, frame.mill)` in `src/content/miller.ts`. Manual machinery commands during Tour return `tour-controls-the-mill`. Run `node --test 'src/simview/*.test.ts'` from `app/` to exercise this wiring against a real worker.
