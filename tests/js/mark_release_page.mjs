/* The release-marking page's script (scripts/mark_release.py PAGE) under a
 * stand-in browser, in node: stdin is {script, index}, stdout what each case
 * saw. A mark key saves and opens the next rock at once, so these press keys
 * as a person does -- held, doubled, during a save -- and count the saves.
 *
 * Each case is its own page: a fresh vm context, the page's own clock
 * (Date.now) moved by hand, and saves that answer only when let go.
 *
 * This is a test fixture. Nothing in the application imports it.
 */
import vm from "node:vm";
import { readFileSync } from "node:fs";

const input = JSON.parse(readFileSync(0, "utf8"));
const tick = () => new Promise(r => setTimeout(r, 0));

async function page(marks = {}) {
  const els = {};
  const handlers = [];
  const clock = { t: 1000 };
  const posts = [];
  let hold = false, letGo = null;
  const ctx = {
    document: { getElementById: id => (els[id] ??= { textContent: "", src: "", max: 0, value: 0 }) },
    Image: function () {},
    alert: () => {},
    addEventListener: (type, fn) => handlers.push(fn),
    Date: { now: () => clock.t },
    fetch: async (url, opt) => {
      if (url === "index.json") return { json: async () => structuredClone(input.index) };
      if (url === "marks.json") return { json: async () => structuredClone(marks) };
      posts.push(JSON.parse(opt.body));
      if (hold) await new Promise(r => { letGo = r; });
      return { ok: true };
    },
  };
  vm.createContext(ctx);
  vm.runInContext(input.script, ctx);
  await tick();
  const p = {
    get di() { return vm.runInContext("di", ctx); },
    get fi() { return vm.runInContext("fi", ctx); },
    get warn() { return els.warn ? els.warn.textContent : ""; },
    posts,
    key(key, more = {}) {
      const e = { key, shiftKey: false, repeat: false, metaKey: false, ctrlKey: false,
                  altKey: false, prevented: false, preventDefault() { e.prevented = true; }, ...more };
      handlers.forEach(h => h(e));
      return e;
    },
    later(ms = 1000) { clock.t += ms; },
    hold() { hold = true; },
    async letGo() { hold = false; letGo && letGo(); letGo = null; await tick(); },
    to(frame) { this.key("Home"); for (let i = 0; i < frame; i++) this.key("ArrowRight"); },
  };
  return p;
}

const out = {};
const ids = input.index.map(d => d.id);

{ // where a rock opens
  const p = await page();
  out.opens = p.fi;
}
{ // a held Enter, and a second one as the next rock opens
  const p = await page();
  p.later();
  p.to(60);
  p.key("Enter");
  await tick();
  const after = { di: p.di, fi: p.fi };
  const held = p.key("Enter", { repeat: true });
  await tick();
  p.later(100);
  p.key("Enter");
  p.key("h");
  p.key("s");
  await tick();
  out.doubled = { after, saves: p.posts.length, di: p.di, marks: p.posts.at(-1),
                  held_prevented: held.prevented };
  p.later();
  p.to(60);
  p.key("Enter");
  await tick();
  out.doubled.later = { saves: p.posts.length, di: p.di };
}
{ // two Enters while the first save is on its way
  const p = await page();
  p.later();
  p.to(60);
  p.hold();
  p.key("Enter");
  p.later();
  p.key("Enter");
  p.key("h");
  await p.letGo();
  out.in_flight = { saves: p.posts.length, di: p.di };
}
{ // off at the tee
  const p = await page();
  p.later();
  p.to(0);
  p.key("Enter");
  await tick();
  const first = { saves: p.posts.length, di: p.di, warn: p.warn };
  p.to(input.low_frame);
  p.key("Enter");
  await tick();
  const low = { saves: p.posts.length, di: p.di, warn: p.warn };
  p.key("ArrowRight");
  const cleared = p.warn;
  p.to(input.ok_frame);
  p.key("Enter");
  await tick();
  out.tee = { first, low, cleared, ok: { saves: p.posts.length, di: p.di } };
}
{ // the browser's own keys are not marks
  const p = await page();
  p.later();
  const e = p.key("s", { metaKey: true });
  p.key("Enter", { ctrlKey: true });
  await tick();
  out.modifiers = { saves: p.posts.length, prevented: e.prevented };
}
{ // a big step, and the ends
  const p = await page();
  const at = p.fi;
  p.key("ArrowUp");
  const up = p.fi;
  p.key("ArrowDown");
  p.key("ArrowDown");
  const down = p.fi;
  p.key("End");
  const end = p.fi;
  p.key("Home");
  out.steps = { at, up, down, end, home: p.fi };
}
{ // back over marked rocks: each opens at its mark
  const marked = input.index[0].frames[input.mark_frame].o;
  const p = await page({ [ids[0]]: marked, [ids[1]]: "held", [ids[2]]: null });
  const opened = { di: p.di, fi: p.fi };
  p.key("[");
  const cant = { di: p.di, fi: p.fi };
  p.key("[");
  const held = { di: p.di, fi: p.fi };
  p.key("[");
  out.back = { opened, cant, held, off: { di: p.di, fi: p.fi } };
}
process.stdout.write(JSON.stringify(out));
