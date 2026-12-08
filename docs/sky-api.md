# The sky: what a capture keys against

`app/src/render/sky-control.ts`. Look only: the sky never moves the simulation. Wind and sails stay their own choice
(`?weather=`, the mill panel, `pose`).

## Address

| parameter | values | meaning |
|---|---|---|
| `sky` | `filmed` `live` `clear` `cloudy` `rain` `fog` `storm` | `filmed` is the calibrated 30 Nov morning and the default; `live` is the weather and clock at the mill now |
| `time` | `HH:MM` | clock at the mill (Europe/Amsterdam). Read for the sun only together with `sky` |
| `date` | `YYYY-MM-DD` | default `2026-11-30`, the day it was filmed. Read only together with `sky` |
| `toward`, `mix` | a weather (not `filmed`/`live`), `0`..`1` | part of the way from `sky` to another weather |
| `windtime` | `HH:MM` | where the filmed wind replay starts when `sky` is given (without `sky`, `time` still means that) |

## Hooks

```ts
__windmill.sky.set({ sky?, time?, date?, toward?, mix? }): boolean   // false until the page is ready
__windmill.sky.get(): { sky, date, time, toward, mix, lamps }          // lamps: the night bake, see below
__windmill.sky.numbers(): { sun, moon, night, weather, horizon, bakeTint } | null   // null on "filmed"
```

- A new `sky` ends a roll-in, as does `toward: null`. `mix` alone moves along the one in progress.
- `time` or `date` while on `filmed` or `live` switches to `clear`.
- `set` is remembered for the visitor (localStorage) like the panel's choice. A capture should name `sky` in its address.
- **After a `set` into the dark, wait for `loading.allReady()` again** before taking a picture: the night bake starts
  downloading then, and `allReady()` is false until it is in.

## The night bake

`bake/whole-mill-lamps/` (the plan's step 6b, `bake_area.py --lamps-only`) is the day bake's atlas lit by the lamps
alone. The app asks for it only once the sun is going down (sun under 1°; never by day, whatever the weather), puts its
light on the same copies and probe grids, and fades it in through dusk. `sky.get().lamps` is `unasked`, `loading`,
`in`, or `none`: no such folder, or one that doesn't fit the day bake (another export or atlas: the console says which),
and then the night looks as it did without it. Indoors it shows at the strength it was baked; from outside at twice
that, as a camera exposed for the dark would see it (`LAMP_GAIN` in `sky-control.ts`). The yard, quay, dock and crane are
painted dark in that bake: their atlas islands are a few texels and picked up a lamp from indoors.

## A held shot

```js
// page: /?sim=off&sound=off&sky=clear&time=15:20
await page.waitForFunction(() => window.__windmill?.loading?.phase === "ready" && window.__windmill.loading.allReady());
await page.evaluate(() => {
  const W = window.__windmill;
  W.freeze(true);
  W.wind.time.value = 0;
  W.pose({ sailDeg: 20, capYawDeg: -101 });
  W.holdCamera({ pos: [-48.18, -53.51, 8], ypr: [42, 8, 0], f_mm: 32, aspect: 16 / 9 });
  W.sky.set({ sky: "cloudy", time: "14:00", date: "2026-11-30", toward: "storm", mix: 0 });
  document.body.classList.add("clean");
});
// each frame n of the shot:
//   W.wind.time.value = n / fps;  W.sky.set({ mix: n / last });  then wait two animation frames and take the picture
```

Clouds, rain and lightning run on `__windmill.wind.time.value` (seconds). Held with `freeze(true)` they move only when
you write it, and writing 0 puts them where they started, so takes repeat (two takes of the above differ by at most 1
level in 255). `set({ mix })` rebuilds the image light, so it costs a few milliseconds a frame.

Before an outside take also check `__windmill.city.state === "ready"`: without its files the app falls back to the old
photo skyline and says so only in the console.

## Shots the film asked for

| shot | settings |
|---|---|
| overcast morning | `sky=filmed` |
| golden hour | `sky=clear&time=15:20` |
| night, city lights | `sky=clear&time=21:00` (no moon on the 30th); `&date=2026-11-24` has a full moon 43° up in the east |
| storm rolling in | start `cloudy`, `toward: "storm"`, `mix` 0 → 1 |

Lightning strikes at wind-clock 4.8, 10.5, 17.9, 22.2, 27.5 s (with `storm`, or scaled by `mix` on the way to it).

## Limits

- Phones get the sun without live shadows; desktop captures have them.
- In a release without the night bake, rooms at night are the day's bake dimmed and warmed.
