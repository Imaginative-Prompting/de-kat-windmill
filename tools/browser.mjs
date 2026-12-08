// Every browser a check opens, muted and local: `const { chromium, webkit } = await quietBrowser()`, never Playwright
// directly. Playwright comes from app/'s install (`cd app && npm install && npx playwright install chromium webkit`).
//
// - Silent. Chrome gets --mute-audio; every page in both engines gets SILENCE before the app's code runs: Web Audio plays
//   into a node at zero gain (WebKit has no --mute-audio), media elements are muted, and speechSynthesis never speaks.
// - Never your own Chrome. Chromium launches are Playwright's Chrome for Testing build (its own app and bundle id), or the
//   Chrome for Testing named by WINDMILL_CHROME (the executable inside "Google Chrome for Testing.app"). A `channel`, or a
//   path to an everyday Chrome, Edge or Brave, is refused. A headless copy of your everyday Chrome can keep the real one
//   from opening while a check runs.
// - Local only. Chrome resolves this computer and nothing else (--host-resolver-rules), and the features that call home
//   at start are off. A check that needs another host names it: chromium.launch({ allowHosts: ["example.org"] }).

import { existsSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");

function playwright() {
  const require = createRequire(join(root, "app/package.json"));
  try {
    return require("playwright");
  } catch {
    throw new Error("Playwright isn't installed: cd app && npm install && npx playwright install chromium webkit");
  }
}

export const SILENCE = () => {
  for (const name of ["AudioContext", "webkitAudioContext"]) {
    const Real = window[name];
    if (typeof Real !== "function" || Real.silent) continue;
    const Quiet = class extends Real {
      get destination() {
        if (!this.quietGain) {
          const gain = this.createGain();
          gain.gain.value = 0;
          gain.connect(super.destination);
          Object.defineProperty(this, "quietGain", { value: gain });
        }
        return this.quietGain;
      }
    };
    Object.defineProperty(Quiet, "silent", { value: true });
    Object.defineProperty(window, name, { value: Quiet, configurable: true, writable: true });
  }
  if (typeof HTMLMediaElement !== "undefined" && !HTMLMediaElement.prototype.play.silent) {
    const play = HTMLMediaElement.prototype.play;
    HTMLMediaElement.prototype.play = Object.assign(function () {
      this.muted = true;
      return play.call(this);
    }, { silent: true });
  }
  const synth = window.speechSynthesis;
  if (synth && !synth.silent) {
    Object.defineProperty(window, "speechSynthesis", {
      configurable: true,
      value: {
        silent: true, speaking: false, pending: false, paused: false,
        getVoices: () => synth.getVoices(),
        speak(u) { setTimeout(() => { u.onstart?.({ type: "start", utterance: u }); u.onend?.({ type: "end", utterance: u }); }, 10); },
        cancel() {}, pause() {}, resume() {},
        addEventListener: (...a) => synth.addEventListener(...a),
        removeEventListener: (...a) => synth.removeEventListener(...a),
      },
    });
  }
};

/** The features that call home when Chrome starts, off (and the ones Playwright turns off itself, which ours would replace). */
const FEATURES = ["NetworkTimeServiceQuerying", "AutofillServerCommunication", "AimEnabled", "AimServerRequestOnStartupEnabled",
  "PreconnectToSearch", "OptimizationHints", "Translate", "MediaRouter", "DialMediaRouteProvider", "GlobalMediaControls",
  "HttpsUpgrades", "LensOverlay", "PaintHolding", "ThirdPartyStoragePartitioning", "DestroyProfileOnBrowserClose",
  "AvoidUnnecessaryBeforeUnloadCheckSync", "BlockOriginHeaderModificationOnRedirect", "AutoDeElevate"];
const LOCAL = ["localhost", "127.0.0.1", "[::1]"];
const HOST = /^(\*\.)?[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*$/i;

/** A Chrome launch's args: its own, one --disable-features holding ours and its, and the resolver rules. */
export function chromiumArgs(args = [], allowHosts = []) {
  const features = new Set(FEATURES), rest = [];
  for (const arg of args) {
    const own = /^--disable-features=(.*)$/.exec(arg);
    if (own) for (const f of own[1].split(",")) f && features.add(f);
    else if (arg.startsWith("--host-resolver-rules=")) throw new Error("tools/browser.mjs sets --host-resolver-rules itself: pass allowHosts");
    else rest.push(arg);
  }
  for (const h of allowHosts) if (typeof h !== "string" || !HOST.test(h)) throw new Error(`allowHosts takes host names, not ${JSON.stringify(h)}`);
  const open = [...new Set([...LOCAL, ...allowHosts])];
  return [...new Set([...rest, "--mute-audio"])].concat(`--disable-features=${[...features].join(",")}`,
    `--host-resolver-rules=MAP * ~NOTFOUND, ${open.map((h) => `EXCLUDE ${h}`).join(", ")}`);
}

/** WINDMILL_CHROME, checked: a Chrome for Testing executable, never an everyday browser. Unset: Playwright's own build. */
export function chromeExecutable() {
  const named = process.env.WINDMILL_CHROME;
  if (!named) return undefined;
  if (!existsSync(named)) throw new Error(`WINDMILL_CHROME=${named} doesn't exist`);
  if (!/Chrome for Testing|chrome-for-testing|ms-playwright/i.test(named) || /\/Google Chrome\.app\/|Microsoft Edge|Brave/i.test(named)) {
    throw new Error(`WINDMILL_CHROME=${named} isn't a Chrome for Testing build. Checks never launch an everyday browser.`);
  }
  return named;
}

function silenced(browser) {
  const newContext = browser.newContext.bind(browser), newPage = browser.newPage.bind(browser);
  browser.newContext = async (...a) => { const c = await newContext(...a); await c.addInitScript(SILENCE); return c; };
  browser.newPage = async (...a) => { const p = await newPage(...a); await p.addInitScript(SILENCE); return p; };
  return browser;
}

function engine(type, isChrome) {
  const options = (o = {}) => {
    const { allowHosts = [], channel, executablePath, ...rest } = o;
    if (!isChrome) return rest;
    if (channel || executablePath) throw new Error("tools/browser.mjs picks the Chrome: set WINDMILL_CHROME, not channel or executablePath");
    return { ...rest, args: chromiumArgs(rest.args, allowHosts), executablePath: chromeExecutable() };
  };
  return {
    name: () => type.name(),
    launch: async (o) => silenced(await type.launch(options(o))),
    launchPersistentContext: async (dir, o) => {
      const c = await type.launchPersistentContext(dir, options(o));
      await c.addInitScript(SILENCE);
      return c;
    },
  };
}

/** { chromium, webkit }: muted, local-only, never an everyday browser. */
export async function quietBrowser() {
  const pw = playwright();
  return { chromium: engine(pw.chromium, true), webkit: engine(pw.webkit, false) };
}
