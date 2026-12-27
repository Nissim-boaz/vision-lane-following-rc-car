// The page asks the computer what to show (state) and shows it; the computer decides everything (sim/phone_screens.py).
// A finger on a button sends that button, and nothing else happens here: what changes comes back with the next state.

const $ = id => document.getElementById(id);
const body = document.body;
const sleep = ms => new Promise(done => setTimeout(done, ms));
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
let state = {screen: "wait"};

// --- talking to the computer ------------------------------------------------------------------

async function ask(what, method = "GET") {
  const answer = await fetch(what, {method, cache: method === "GET" ? "default" : "no-store", signal: AbortSignal.timeout?.(2500)});
  body.classList.remove("offline");
  return answer;
}
const offline = () => body.classList.add("offline");
const tap = what => ask(`tap/${what}`, "POST").catch(offline);

// STOP is sent again until the computer has it
async function stop() {
  fingers.clear();
  for (let i = 0; i < 10; i++) {
    try { await ask("tap/stop", "POST"); return; } catch { offline(); }
  }
}

// an element, its classes, what a tap on it sends, and its children
function make(tag, {on, ...properties} = {}, ...children) {
  const element = Object.assign(document.createElement(tag), properties);
  if (on) element.dataset.tap = on;
  element.append(...children);
  return element;
}

// rebuild a part of the page only when it has changed, or a finger would lose the button it is on
const shown = new Map();
function fill(id, what, build) {
  const now = JSON.stringify(what);
  if (shown.get(id) !== now) { shown.set(id, now); $(id).replaceChildren(...build()); }
}
const put = (id, text) => { if ($(id).textContent !== text) $(id).textContent = text; };

// --- the three screens --------------------------------------------------------------------------

const show = {
  wait() {},

  title({choices, selected, waiting, message}) {
    fill("choices", [choices, selected, waiting], () => choices.map((choice, i) => {
      const about = choice.key === "live" && waiting ? "Connecting to the car" : choice.about;
      return make("button", {className: i === selected ? "plate on" : "plate", on: waiting ? "back" : choice.key},
        make("img", {src: `letters/${choice.key}`, alt: choice.name}), ...(choice.key === "live" ? [make("i")] : []), make("span", {}, about));
    }));
    put("message", message ?? (waiting ? "Tap to stop waiting" : ""));
  },

  tracks({cards, kinds, kind, message, busy, race, home}) {
    $("tracks").classList.toggle("busy", busy);
    $("home").hidden = !home;
    $("to_race").hidden = !race;
    put("note", busy ? "Finish on the computer what is open there" : message ?? "");
    fill("cards", [cards, kind], () => cards.map(card => make("div", {className: "card"},
      make("button", {on: `card/${card.i}`},
        card.picture ? make("img", {src: `picture/${card.picture}`, alt: ""}) : make("div", {className: "none"}),
        make("b", {}, card.title), make("small", {}, card.facts || "\u00a0")),
      ...(card.random ? [make("div", {}, ...kinds.map((name, k) => make("button", {on: `kind/${k}`, className: k === kind ? "on" : ""}, name)),
        make("button", {on: "new"}, "New"))] : []))));
  },

  drive(s) {
    body.dataset.mode = s.mode;
    for (const [name, on] of Object.entries({recording: s.recording, paused: s.paused, viewing: s.view, simulator: s.simulator,
      menu: s.menu, back: s.speed < 0})) body.classList.toggle(name, Boolean(on));
    fill("chips", s.chips, () => s.chips.map(text => make("span", {}, text)));
    $("doing").style.display = s.doing ? "flex" : "none";
    if (s.doing) { $("doing").dataset.color = s.doing.color; $("doing").lastChild.textContent = s.doing.text; }
    fill("banners", [s.banners, s.over, s.paused], () => [
      ...s.banners.map(({text, calm}) => make("div", {className: calm ? "calm" : ""}, text)),
      ...(s.over ? [make("button", {on: "restart"}, "Race again")] : s.paused ? [make("button", {on: "pause"}, "Resume")] : [])]);
    fill("items", [s.menu, s.menu_at], () => (s.menu ?? []).map((name, i) =>
      make("button", {on: `item/${i}`, className: i === s.menu_at ? "on" : ""}, name)));

    put("speed", s.speed < 0 ? `R ${-s.speed}%` : `${s.speed}%`);
    put("speed_line", s.speed_line);
    put("speed_end", `${s.speed_end}`);
    $("arc").setAttribute("stroke-dasharray", `${270 * Math.min(1, Math.abs(s.speed) / s.speed_end)} 360`);
    $("arc").style.visibility = s.speed ? "visible" : "hidden";
    put("wheel_text", `WHEEL ${s.wheel}%`);
    $("wheel").setAttribute("transform", `rotate(${(s.wheel - 50) / 50 * 90} 75 63)`);
    showMap(s.map);
    showBattery(s.battery);
  },
};

function showMap(map) {
  $("map").style.display = map ? "block" : "none";
  if (!map) return;
  const [picture, line, car] = [$("map").querySelector("img"), $("map").querySelector("polyline"), $("map").querySelector("i")];
  if (picture.dataset.name !== map.picture) { picture.dataset.name = map.picture; picture.src = `picture/${map.picture}`; }
  line.setAttribute("points", map.trail.map(at => at.join()).join(" "));
  const at = map.trail.at(-1);
  car.style.display = at ? "block" : "none";
  if (at) Object.assign(car.style, {left: `${100 * at[0]}%`, top: `${100 * at[1]}%`});
}

// the same bars and colors as in the window (sim/broadcast.py, BATTERY_COLORS); grey until the car drove a few seconds
function showBattery(battery) {
  $("battery").style.display = battery ? "flex" : "none";
  if (!battery) return;
  const color = ["--curb", "--curb", "--warn", "--good", "--good"][battery.bars ?? 0];
  $("battery").style.setProperty("--bar", `var(${color})`);
  [...$("battery").children].forEach((bar, i) => bar.classList.toggle("on", i < (battery.bars ?? 0)));
  $("battery").setAttribute("aria-label", battery.bars == null ? "Battery not known yet" : `Battery ${battery.bars} of 4`);
}

// --- the opening: the start lights go on while the night picture arrives, and then it is lights out ---------

async function opening() {
  const skip = new Promise(done => $("lights").addEventListener("pointerdown", done, {once: true}));
  const lights = async () => {
    const arrived = document.querySelector("#night img").decode().catch(() => {});
    const lamps = [...$("lights").querySelectorAll("i")];
    for (const lamp of lamps) {
      await sleep(260);
      if (lamp === lamps.at(-1)) await Promise.race([arrived, sleep(6000)]);
      lamp.classList.add("on");
    }
    await sleep(500);
  };
  await Promise.race([lights(), skip]);
  body.classList.remove("starting");
  $("title").classList.add("go");
  await sleep(1200);
  $("title").classList.remove("go");        // or a plate that is built anew would slide in again
}

// --- what goes on all the time -------------------------------------------------------------------

async function followState() {
  for (;;) {
    if (!document.hidden) {             // a phone that was put away is silent, and the computer stops a car it drove by hand
      try {
        state = await (await ask("state")).json();
        body.dataset.screen = state.screen;
        show[state.screen](state);
      } catch { offline(); }
    }
    await sleep(state.screen === "drive" ? 100 : 200);
  }
}

// one picture after the other, as fast as the network brings them
async function followPicture(what, images, wanted) {
  for (;;) {
    try {
      if (document.hidden || !wanted()) { await sleep(150); continue; }
      const answer = await ask(what);
      if (!answer.ok) throw answer.status;
      const old = images[0].src, now = URL.createObjectURL(await answer.blob());
      for (const image of images) image.src = now;
      await images[0].decode().catch(() => {});
      if (old) URL.revokeObjectURL(old);
    } catch { await sleep(300); }
  }
}

// the driving keys under the fingers: sent when they change, and again every 0.1 s while one is held
const fingers = new Map();              // finger -> key
let touched = "", wake = () => {};
async function followFingers() {
  for (let sent = "";;) {
    const keys = [...new Set([...fingers.values(), ...touched])].join("");
    touched = "";
    if (keys || sent) {
      try { await ask(`hold/${keys || "-"}`, "POST"); sent = keys; } catch { offline(); }
    }
    if (!touched && [...new Set(fingers.values())].join("") === sent) await Promise.race([sleep(100), new Promise(done => wake = done)]);
  }
}

// --- the fingers -----------------------------------------------------------------------------------

for (const button of document.querySelectorAll("[data-hold]")) {
  button.addEventListener("pointerdown", event => {
    button.setPointerCapture(event.pointerId);
    fingers.set(event.pointerId, button.dataset.hold);
    touched += button.dataset.hold;
    button.classList.add("held");
    wake();
  });
  for (const end of ["pointerup", "pointercancel", "lostpointercapture"]) button.addEventListener(end, event => {
    fingers.delete(event.pointerId);
    button.classList.remove("held");
    wake();
  });
}

// the whole screen, and sideways: only some phones let a page do that (an iPhone does not), and only from a tap
const canFill = Boolean(document.documentElement.requestFullscreen);
async function fillScreen() {
  try {
    await document.documentElement.requestFullscreen({navigationUI: "hide"});
    await screen.orientation.lock("landscape");
  } catch { /* then the page stays as it is */ }
}
body.classList.toggle("can_fill", canFill);
$("full").addEventListener("click", () => document.fullscreenElement ? document.exitFullscreen() : fillScreen());

document.addEventListener("click", event => {
  const what = event.target.closest("[data-tap]")?.dataset.tap;
  if (!what) return;
  tap(what);
  if (canFill && !document.fullscreenElement && (what === "live" || what.startsWith("card/"))) fillScreen();
});
$("stop").addEventListener("pointerdown", stop);                                         // from the moment it is touched
$("stop").addEventListener("click", event => { if (event.detail === 0) stop(); });      // from a keyboard
document.addEventListener("contextmenu", event => event.preventDefault());

// --- begin --------------------------------------------------------------------------------------------

async function begin() {
  try { state = await (await ask("state")).json(); } catch { offline(); }
  if (!state.moves && !calm) {          // a car that already drives is not hidden behind an opening
    body.classList.add("starting");
    opening();
  }
  followState();
  followFingers();
  followPicture("live", [$("live"), $("around")], () => state.screen === "drive");
  followPicture("above", [$("above")], () => state.screen === "drive" && state.view);
}
begin();
