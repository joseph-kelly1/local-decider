"use strict";
// One page at a time. The address after # says which one, so reloading or coming back later shows the same page.

const $ = s => document.querySelector(s), all = s => [...document.querySelectorAll(s)];
const esc = t => String(t ?? "").replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const pct = x => `${Math.round(100 * x)}%`;
const coded = path => path.split("/").map(encodeURIComponent).join("/");      // the name of a model can have any letter in it
const go = where => { const to = "#/" + coded(where); if (location.hash === to) show(); else location.hash = to; };

let turn = 0;          // changes with every page, so an old page's timers stop
let sentence = "", instead = null, choice = null;      // what was typed, kept while moving between pages
let computer = null;   // the last check

class Problem extends Error { constructor(said) { super(said.problem); this.said = said; } }

async function ask(path, body) {
  let answer;
  try {
    answer = await fetch("api/" + (path.startsWith("project/") ? coded(path) : path), body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch { $(".gone").hidden = false; throw new Problem({ problem: "The app isn't running.", gone: true }); }
  $(".gone").hidden = true;
  const said = await answer.json().catch(() => ({ problem: "The app gave no answer that this page understands." }));
  if (!answer.ok) throw new Problem(said);
  return said;
}

// --- pieces

const heading = (title, text) => `<h1 tabindex="-1">${esc(title)}</h1>${text ? `<p class="lead">${esc(text)}</p>` : ""}`;
const option = (id, title, text, on, tag) => `<button class="opt" role="radio" data-id="${esc(id)}" aria-checked="${!!on}"><span class="dot"></span><span><b>${esc(title)}${tag ? `<span class="tag">${esc(tag)}</span>` : ""}</b>${text ? `<small>${esc(text)}</small>` : ""}</span></button>`;
const options = html => `<div role="radiogroup">${html}</div>`;
const row = (title, text, right = "", id) => `<${id ? `button data-id="${esc(id)}"` : "div"} class="row"><div><b>${esc(title)}</b>${text ? `<small>${esc(text)}</small>` : ""}</div>${right}</${id ? "button" : "div"}>`;
const buttons = (main, link, off) => `<p class="bad" role="alert" hidden></p><div class="go"><button class="btn main"${off ? " disabled" : ""}>${esc(main)}</button>${link ? `<button class="link">${esc(link)}</button>` : ""}</div>`;
const waiting = text => `<div class="wait" role="status"><span class="spin"></span><span>${esc(text)}</span></div>`;
const good = text => `<span class="ok">✓ ${esc(text)}</span>`;
const picked = () => $('.opt[aria-checked="true"]')?.dataset.id;

function draw(part, step, html, back) {
  $(".in").className = "in";
  $(".in").innerHTML = html;
  $(".where").textContent = part;
  $(".bar").hidden = !step;
  $(".bar").innerHTML = step ? [1, 2, 3, 4, 5, 6].map(n => `<i class="${n <= step ? "on" : ""}"></i>`).join("") : "";
  if (step) { $(".bar").setAttribute("aria-valuenow", step); $(".bar").setAttribute("aria-label", `Step ${step} of 6: ${part}`); }
  $(".back").hidden = back === undefined;
  $(".back").onclick = typeof back === "function" ? back : () => go(back);
  document.title = part === "Models" ? "Local Decider" : `${part} · Local Decider`;
}

function fail(error) {
  if (error.said?.gone) return;
  const p = $(".bad");
  if (p) { p.textContent = error.message; p.hidden = false; } else throw error;
}

// a click that asks the app for something: the button waits, and a problem is shown next to it
function on(selector, work) {
  all(selector).forEach(b => b.addEventListener("click", async event => {
    const bad = $(".bad"), mine = turn;
    if (bad) bad.hidden = true;
    b.disabled = true;
    try { await work(b, event); } catch (error) { if (!(error instanceof Problem)) console.error(error); if (mine === turn) fail(error); }
    b.disabled = false;
  }));
}

// asks again and again. A problem stays on the page until an answer comes
async function every(seconds, work) {
  const mine = turn;
  let shown = "", older = "";
  while (mine === turn) {
    try {
      if (await work(() => mine === turn) === false) return;
      if (shown && $(".bad")?.textContent === shown) { $(".bad").textContent = older; $(".bad").hidden = !older; }
      shown = "";
    } catch (error) { if (mine === turn && !error.said?.gone) {
      if (!shown) older = $(".bad:not([hidden])")?.textContent || "";
      fail(error); shown = error.message;
    } }
    await new Promise(r => setTimeout(r, 1000 * seconds));
  }
}

function duration(s) {
  const m = Math.round(s / 60);
  return s < 50 ? "less than 1 min" : m < 90 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}
const clock = s => s < 3600 ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}` : `${Math.floor(s / 3600)}:${String(Math.floor(s % 3600 / 60)).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

// --- your models

async function models() {
  const { projects, ready } = await ask("everything");
  if (!projects.length) return go("where");
  const state = p => p.problem ? '<span class="no">Stopped</span>' : p.phase === "finished" ? `<span class="ok">${pct(p.accuracy)}</span>` : `<span class="slow">${p.phase === "questions" ? "Has questions" : p.running ? "Training" : "Paused"}</span>`;
  draw("Models", 0, heading("Your models") + `<div class="rows">${projects.map(p => row(p.title || p.sentence, p.title ? p.sentence : "", state(p), p.id)).join("")}</div>` + buttons("Make a new one", ready ? "Change computer or teacher" : ""));
  on(".row", b => go("model/" + b.dataset.id));
  on(".btn.main", () => { sentence = ""; instead = null; go(ready ? "task" : "where"); });
  on(".link", () => go("where"));
}

// --- 1 the computer

async function where() {
  const { settings, projects } = await ask("everything");
  draw("Computer", 1, heading("Where should the training happen?", "The finished model is small and runs on your own computer either way.") +
    options(option("here", "On this computer", "Nothing to set up.", !settings.remote) + option("there", "On another computer of mine", "For example a gaming PC or a server at home. The finished model is copied back here.", settings.remote)) + buttons("Continue"), projects.length ? "models" : undefined);
  on(".btn.main", async () => {
    if (picked() === "there") return go("other");
    if (settings.remote) await ask("settings", { remote: null, ollama_there: false, limits: {} });
    computer = null;
    go("computer");
  });
}

async function other() {
  const { settings } = await ask("everything");
  draw("Computer", 1, heading("Connect your other computer", "It has to be on, and it has to accept logins over SSH.") +
    `<form><label for="name">Its name or address</label><input class="text" id="name" name="host" placeholder="sam@gaming-pc" autocapitalize="off" autocomplete="off" spellcheck="false" value="${esc(settings.remote)}">
     <label for="password">Your password there</label><input class="text" id="password" type="password" autocomplete="off" placeholder="Leave empty if you log in without one">
     <p class="note">Your password is used once and never saved. This app then adds its own login key on that computer, so it can reconnect by itself. The finished model is copied here and the project's files there are removed.</p>` + buttons("Check this computer") + "</form>", "where");
  $("form").onsubmit = event => event.preventDefault();       // Enter also clicks the button, and that does the work
  on(".btn.main", async b => {
    const host = $("#name").value.trim(), password = $("#password").value;
    if (!host) { $("#name").focus(); throw new Problem({ problem: "Type its name or address." }); }
    b.textContent = "Checking…";
    try {
      const limits = host === settings.remote ? settings.limits : {};
      computer = await ask("machine", { remote: host, password, limits });
      await ask("settings", { remote: host, limits });
      go("computer");
    } catch (error) {
      if (error.said?.password) $("#password").focus();
      throw error;
    } finally { b.textContent = "Check this computer"; }
  });
}

async function check() {
  const { settings } = await ask("everything"), mine = turn, back = settings.remote ? "other" : "where";
  if (!computer) {
    draw("Computer", 1, heading(settings.remote ? "Looking at the other computer" : "Looking at this computer") + waiting("This takes a few seconds.") + '<p class="bad" hidden></p>', back);
    computer = await ask("machine", { remote: settings.remote, limits: settings.limits });
    if (mine !== turn) return;
  }
  const c = computer, sign = { good: good("Good"), ok: '<span class="slow">Works, slower</span>', no: '<span class="no">Not enough</span>' }, bad = c.level === "no";
  draw("Computer", 1, heading(settings.remote ? c.title.replace("This computer", c.name) : c.title, c.text) + `<div class="rows">${c.rows.map(r => row(r.name, r.text, sign[r.level])).join("")}</div>` + buttons(bad ? "Check again" : "Continue", bad ? "" : "Check again"), back);
  const again = () => { computer = null; show(); };
  on(".btn.main", () => bad ? again() : go("limits"));
  on(".link", again);
}

async function limits() {
  if (!computer) return go("computer");
  const { settings } = await ask("everything"), c = computer, set = settings.limits;
  const slider = (id, name, least, most, value, unit, all) => `<div class="amount"><label for="${id}" style="margin:0">${name}</label><span><output>${value}</output> of ${all || `${most} ${unit}`}</span></div><input type="range" id="${id}" min="${least}" max="${most}" value="${value}">`;
  const now = (id, most, usual) => Math.min(most, set[id] || usual || most);
  draw("Computer", 1, heading("How much may it use while training?", "Leave some free if you want to keep using that computer. Everything is given back when training ends.".replace("that", settings.remote ? "that" : "this")) +
    (c.gpu ? slider("gpu_gb", "Graphics memory", c.gpu.least, c.gpu.total, now("gpu_gb", c.gpu.total), "GB") : "") +
    (c.ram ? slider("ram_gb", "Memory", c.ram.least, c.ram.plenty, now("ram_gb", c.ram.plenty), "GB", `${c.ram.total} GB`) : "") +
    slider("cores", "Processor", 1, c.cores, now("cores", c.cores, c.usual_cores), "cores") +
    '<p class="note"></p>' + buttons("Continue"), "computer");
  const value = id => $("#" + id) ? +$("#" + id).value : 0;
  const say = () => {
    all("input[type=range]").forEach(i => { i.previousElementSibling.querySelector("output").textContent = i.value; });
    const slow = [];
    if (c.gpu && value("gpu_gb") < c.gpu.plenty && c.gpu.total >= c.gpu.plenty) slow.push(`With less than ${c.gpu.plenty} GB of graphics memory, training can take several times as long.`);
    if (c.ram && value("ram_gb") < c.ram.plenty) slow.push(`With less than ${c.ram.plenty} GB of memory it works in smaller pieces, which is slower.`);
    if (!c.gpu && value("cores") < Math.min(8, c.cores)) slow.push("Fewer cores take longer.");
    $(".note").textContent = slow.length ? slow.join(" ") + " The result is just as good." : (c.gpu ? "It also takes about 4 GB of ordinary memory, whatever you choose here. " : "More memory than this wouldn't make it faster. ") + "These limits are for the training. An AI that runs on this computer and writes the examples decides for itself how much it uses.";
  };
  all("input[type=range]").forEach(i => { i.oninput = say; });
  say();
  on(".btn.main", async () => {
    await ask("settings", { limits: { gpu_gb: value("gpu_gb") === c.gpu?.total ? 0 : value("gpu_gb"), ram_gb: value("ram_gb") === c.ram?.plenty ? 0 : value("ram_gb"), cores: value("cores") === c.cores && c.gpu ? 0 : value("cores") } });
    computer = null;
    go("teacher");
  });
}

// --- 2 the teacher

async function teacher() {
  draw("Teacher", 2, heading("Who should teach your model?", "A larger AI writes practice examples and explains the right answers. You need it only for the training.") + waiting("Looking for what you already have.") + '<p class="bad" role="alert" hidden></p>', "limits");
  let before = "";
  const local = (t, where, place) => {
    const ready = t.models.length, s = where === "there" ? t.suggest_there : t.suggest, busy = t.pull.busy && t.pull.there === (where === "there");
    if (busy) return row(place, `Downloading ${t.pull.model}${t.pull.share ? `: ${pct(t.pull.share)}` : ""}`, '<span class="spin"></span>');
    if (!t.running) return row(place, "Free and private. Needs Ollama, which isn't running. This page notices when it is.", where === "there" ? '<span class="slow">Not found</span>' : '<a class="btn small" href="https://ollama.com/download" target="_blank" rel="noopener">Get Ollama</a>');
    if (!ready) return row(place, `Free and private. ${s.name} is a ${s.gb} GB download. ${s.note}`, `<button class="btn small" data-pull="${esc(s.id)}" data-there="${where === "there" ? 1 : ""}">Download</button>`);
    return row(place, `Free, and what you write stays on your computers. ${t.models.length === 1 ? nice(t.models[0].name) : `${t.models.length} models`} in Ollama.`, good("Ready"));
  };
  every(3, async alive => {
    const t = await ask("teachers");
    if (!alive()) return false;
    const seen = JSON.stringify(t);
    if (seen === before) return;
    before = seen;
    const more = { pull: t.pull, suggest: t.suggestion, suggest_there: t.suggestion_there }, any = t.here.models.length || t.there?.models.length || t.accounts.some(a => a.signed_in);
    draw("Teacher", 2, heading("Who should teach your model?", "A larger AI writes practice examples and explains the right answers. You need it only for the training. Connect one, or two that work together.") +
      `<div class="rows">${local({ ...t.here, ...more }, "here", "An AI on this computer")}${t.there ? local({ ...t.there, ...more }, "there", `An AI on ${t.host.split("@").pop()}`) : ""}${t.accounts.map(a => row(a.name, a.signed_in ? `Uses your ${a.name} plan${a.plan ? ` (${a.plan})` : ""}` : a.about, a.signed_in ? good("Connected") : `<button class="btn small" data-connect="${a.id}">Connect</button>`)).join("")}</div>` + buttons("Continue", "", !any), "limits");
    if (t.pull.problem) fail(new Problem({ problem: t.pull.problem }));
    on("[data-connect]", b => go("connect/" + b.dataset.connect));
    on("[data-pull]", async b => { before = ""; await ask("pull", { model: b.dataset.pull, there: !!b.dataset.there }); });
    on(".btn.main", () => go("team"));
  });
}

async function connect(id) {
  const back = () => { ask("stop-sign-in", {}).catch(() => 0); go("teacher"); };
  let before = "", elsewhere = null;
  const line = (state, text, small) => `<li class="${state}"><span class="m">${state === "done" ? "✓" : ""}</span><span>${esc(text)}${small ? `<small>${esc(small)}</small>` : ""}</span></li>`;
  draw("Teacher", 2, waiting("One moment.") + '<p class="bad" role="alert" hidden></p>', back);
  every(1, async alive => {
    const c = await ask("connection?account=" + encodeURIComponent(id));
    if (!alive()) return false;
    if (elsewhere === null) elsewhere = !c.here;
    if (JSON.stringify([c, elsewhere]) === before) return;
    before = JSON.stringify([c, elsewhere]);
    const s = c.sign_in, phase = s?.phase, note = `<p class="note"><b>Worth knowing.</b> Your description, your answers and the examples are sent to ${esc(c.name)}. ${esc(c.note)}</p>`;
    let html, main, link;
    if (c.signed_in) html = `<ol class="steps">${line("done", `${c.name} is connected`, c.plan ? `Your plan: ${c.plan}` : "")}</ol>${note}`, main = "Continue", link = "Disconnect";
    else if (!c.installed) html = `<ol class="steps">${line("now", c.installing ? `Installing ${c.name}'s program` : `Install ${c.name}'s program`, c.installing ? "This can take a few minutes." : "It is free, comes from their own website, and is added to your user account and your terminal's settings.")}${line("", `Sign in on ${c.name}'s page`)}</ol>${note}`, main = c.installing ? "" : "Install it", link = "";
    else {
      const small = phase === "checking" ? "Checking." : phase === "starting" ? "Getting the page ready." : phase === "waiting" ? s.wants_code ? "Open the page, sign in, then paste the code it shows you." : s.code ? "Open the page and type this code there." : "It opens in a new tab. This page continues by itself." : "";
      html = `<ol class="steps">${line("done", `${c.name}'s program is installed`)}${line(phase && phase !== "failed" ? "now" : "", `Sign in on ${c.name}'s page`, small)}</ol>${phase === "waiting" && s.code ? `<p class="code">${esc(s.code)}</p>` : ""}${note}` +
        (phase === "waiting" && s.wants_code ? `<label for="code">The code from ${esc(c.name)}'s page</label><div class="try"><input class="text" id="code" autocomplete="off" spellcheck="false"><button class="btn" id="give">Use it</button></div>` : "");
      main = ["waiting", "starting", "checking"].includes(phase) ? "" : "Sign in";
      link = elsewhere ? "My browser is on this computer" : "My browser is on another computer";
    }
    draw("Teacher", 2, heading(`Connect ${c.name}`, `You sign in on ${c.name}'s own page. This app never sees your password.`) + html + `<p class="bad" role="alert" hidden></p><div class="go">${phase === "waiting" && !c.signed_in ? `<a class="btn main" target="_blank" rel="noopener noreferrer" href="${esc(/^https:\/\//.test(s.url) ? s.url : "")}">Open ${esc(c.name)}'s sign-in page</a>` : main ? `<button class="btn main">${esc(main)}</button>` : ""}${link ? `<button class="link">${esc(link)}</button>` : ""}</div>`, back);
    if (c.problem || phase === "failed") fail(new Problem({ problem: c.problem || s.message }));
    on("button.btn.main", async () => c.signed_in ? go("teacher") : void await ask(c.installed ? "sign-in" : "install", { account: id, here: !elsewhere }));
    on("#give", () => ask("code", { account: id, code: $("#code").value }));
    on(".link", async b => {
      if (c.signed_in) {
        if (!b.dataset.sure) { b.dataset.sure = 1; b.textContent = `Sign ${c.name} out for everything on this computer?`; return; }
        await ask("sign-out", { account: id });
      } else {
        elsewhere = !elsewhere;
        if (phase === "waiting" || phase === "starting") await ask("sign-in", { account: id, here: !elsewhere });
      }
    });
  });
}

const nice = id => {
  const account = id.match(/^(claude|chatgpt|google):(.+)$/);
  if (account) return account[1] === "claude" ? `Claude ${account[2][0].toUpperCase()}${account[2].slice(1)}` : `${{ chatgpt: "ChatGPT", google: "Google" }[account[1]]} ${account[2]}`;
  const [name, tag] = id.replace(":latest", "").split(":"), m = name.split("/").pop().match(/^([a-z]+?)-?(\d[\d.]*)?(-.+)?$/i);
  return `${m ? `${m[1][0].toUpperCase()}${m[1].slice(1)}${m[2] ? " " + m[2] : ""}${m[3] || ""}` : name}${tag ? ` (${tag})` : ""}`;
};
const isAccount = id => /^(claude|chatgpt|google):/.test(id || "");

// every AI that can be used now, and what we would choose
async function available() {
  const t = await ask("teachers"), found = [], there = t.settings.remote && t.there?.models.length ? t.host.split("@").pop() : "";
  for (const a of t.accounts.filter(a => a.signed_in)) {
    try { for (const m of (await ask("models?account=" + a.id)).models) found.push({ ...m, label: `${a.name}: ${m.name}`, group: a.name }); } catch (error) { if (error.said?.gone) throw error; }
  }
  for (const m of t.there?.models || []) found.push({ ...m, there: true, label: nice(m.name), group: "On " + there, suggested: m.id === t.suggestion_there.id });
  for (const m of t.there?.models.length ? [] : t.here.models) found.push({ ...m, label: nice(m.name), group: "On this computer", suggested: m.id === t.suggestion.id });
  const free = found.filter(m => !isAccount(m.id)), paid = found.filter(m => isAccount(m.id));
  const usable = m => m && found.some(f => f.id === m);
  const cheap = (free.find(m => m.good) || paid.find(m => m.role === "helper") || free[0] || paid[0])?.id, strong = (paid.find(m => m.role === "lead") || free.filter(m => m.id !== cheap).sort((a, b) => b.good - a.good || b.gb - a.gb)[0])?.id;
  const s = t.settings;
  return { found, cheap, strong: strong === cheap ? null : strong, single: (free.find(m => m.good) || paid.find(m => m.role === "lead") || free[0] || paid[0])?.id, settings: { ...s, teacher: usable(s.teacher) ? s.teacher : null, lead: usable(s.lead) ? s.lead : null } };
}
const cost = (id, requests) => isAccount(id) ? `about ${requests} requests from your plan` : "free";
const save = (a, one, two) => ask("settings", { teacher: one, lead: two || null, ollama_there: a.found.some(m => m.there) });

async function team() {
  draw("Teacher", 2, heading("One AI or two?") + waiting("One moment."), "teacher");
  const mine = turn, a = await available();
  if (mine !== turn) return;
  if (!a.found.length) return go("teacher");
  const s = a.settings;
  choice ??= s.teacher ? { one: s.lead ? a.single : s.teacher, helper: s.lead ? s.teacher : a.cheap, lead: s.lead || a.strong, two: !!s.lead } : { one: a.single, helper: a.cheap, lead: a.strong, two: false };
  const c = choice, can = c.lead && c.lead !== c.helper;
  draw("Teacher", 2, heading("One AI or two?", "You can let a strong AI do the thinking and a cheaper one do the bulk of the writing.") + options(
    option("one", "One does everything", `Simplest. ${nice(c.one)} does it all: ${cost(c.one, 300)}.`, !c.two || !can) +
    (can ? option("two", "A strong one leads, a cheaper one helps", `The strong one asks you the questions, plans, and checks the work. The other writes the examples. ${nice(c.lead)} leads: ${cost(c.lead, 60)}. ${nice(c.helper)} helps: ${cost(c.helper, 270)}.`, c.two) : "")) +
    (can ? "" : '<p class="note">With a second AI connected, a strong one could lead and a cheaper one help.</p>') + buttons("Continue", a.found.length > 1 ? "Choose other models" : ""), "teacher");
  on(".btn.main", async () => { c.two = picked() === "two"; await save(a, c.two ? c.helper : c.one, c.two ? c.lead : null); go("task"); });
  on(".link", () => { c.two = picked() === "two"; go("choose"); });
}

async function choose() {
  if (!choice) return go("team");
  const mine = turn, a = await available(), c = choice;
  if (mine !== turn) return;
  const list = (id, label, now, text) => `<label for="${id}">${label}</label><select id="${id}">${[...new Set(a.found.map(m => m.group))].map(g => `<optgroup label="${esc(g)}">${a.found.filter(m => m.group === g).map(m => `<option value="${esc(m.id)}"${m.id === now ? " selected" : ""}>${esc(m.label)}${m.about ? esc(": " + m.about) : m.suggested ? ": the one we suggest" : ""}</option>`).join("")}</optgroup>`).join("")}</select><p class="lead" style="margin:8px 0 0;font-size:14px">${text}</p>`;
  draw("Teacher", 2, heading("Choose the models") + (c.two ? list("lead", "Leads", c.lead, "Asks you the questions, plans, and checks the work. Take the strongest you have.") + list("helper", "Helps", c.helper, "Writes and sorts hundreds of examples. Take a cheaper or a free one.")
    : list("one", "Does everything", c.one, "It asks you the questions, plans, and writes and sorts hundreds of examples.")) + buttons("Use these"), "team");
  on(".btn.main", () => {
    if (c.two && $("#lead").value === $("#helper").value) throw new Problem({ problem: "Choose two different ones, or go back and let one do everything." });
    if (c.two) Object.assign(c, { lead: $("#lead").value, helper: $("#helper").value }); else c.one = $("#one").value;
    go("team");
  });
}

// --- 3 the task

async function task() {
  const { settings, projects } = await ask("everything");
  if (!settings.teacher) return go("where");
  draw("Task", 3, heading("What should it decide?", "Describe it in your own words. One sentence is enough.") +
    `<textarea aria-label="What should it decide?" placeholder="Sort messages from customers into billing, delivery or returns.">${esc(sentence)}</textarea><div class="tries">${["Tell me if a text message is spam", "Is this review positive?", "How urgent is this email, from 1 to 5?"].map(t => `<button>${t}</button>`).join("")}</div>
     <label class="check"><input type="checkbox"${settings.search ? " checked" : ""}><span>Look for real examples online<small>Searches public collections with general words. Names and details you type are left out.</small></span></label>` + buttons("Continue"), projects.length ? "models" : "team");
  const box = $("textarea");
  box.oninput = () => { sentence = box.value; };
  box.onkeydown = event => { if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) $(".btn.main").click(); };
  if (matchMedia("(min-width:561px)").matches) box.focus();
  all(".tries button").forEach(b => { b.onclick = () => { box.value = sentence = b.textContent; box.focus(); }; });
  on(".btn.main", async () => { const p = await ask("make", { sentence: box.value, search: $("input[type=checkbox]").checked, instead }); instead = p.id; go("model/" + p.id); });
}

// --- 4 to 6 one model: its questions, its training, its result

async function model(id, part, number) {
  const mine = turn, p = await ask("project/" + id);
  if (mine !== turn) return;
  if (p.phase === "questions") return part === "question" && p.questions?.length ? question(p, +number) : questions(p);
  if (p.phase === "training") return training(p);
  return part === "many" ? many(p) : part === "code" ? code(p) : part === "details" ? details(p) : result(p);
}

function questions(p) {
  const back = () => { sentence = p.sentence; instead = p.id; go("task"); };
  const look = q => {
    if (q.problem) {
      draw("Questions", 4, heading("That didn't work") + `<p class="lead">${esc(q.problem)}</p>` + buttons("Try again"), back);
      on(".btn.main", async () => { await ask(`project/${p.id}/go-on`, {}); show(); });
    } else if (q.phase !== "questions") show();
    else if (q.questions?.length) go(`model/${p.id}/question/${Math.min(q.questions.length, (q.answers || []).filter(Boolean).length + 1)}`);
    else if (q.questions) ask(`project/${p.id}/answer`, {}).then(show, fail);     // nothing worth asking
    else if (!q.running && !q.wanted) ask(`project/${p.id}/go-on`, {}).then(show, fail);
    else return true;
    return false;
  };
  draw("Questions", 4, heading("Thinking about what to ask you", `“${p.sentence}”`) + waiting("Usually a minute or two. A few short questions come next, and then you're done.") + '<p class="bad" hidden></p>', back);
  if (look(p)) every(1.5, async alive => { const q = await ask("project/" + p.id); return alive() && look(q); });
}

function question(p, n) {
  const q = p.questions[n - 1], total = p.questions.length;
  if (!q) return go("model/" + p.id);
  const before = p.answers?.[n - 1]?.answer, own = before && !q.answers.includes(before) ? before : "";
  const back = n > 1 ? `model/${p.id}/question/${n - 1}` : () => { sentence = p.sentence; instead = p.id; go("task"); };
  draw("Questions", 4, heading(q.question, `Question ${n} of ${total}. ${q.why.replace(/[.\s]*$/, ".")}`) + options(q.answers.map((a, i) => option(i, a, "", own ? false : before ? a === before : i === 0, i === 0 ? "My guess" : "")).join("")) +
    `<input class="text" id="own" placeholder="Or say it in your own words" aria-label="Your own answer" maxlength="1000" value="${esc(own)}">` + buttons(n === total ? "Start training" : "Next"), back);
  $("#own").oninput = () => { if ($("#own").value.trim()) all(".opt").forEach(o => o.setAttribute("aria-checked", false)); };
  $("#own").onkeydown = event => { if (event.key === "Enter") $(".btn.main").click(); };
  on(".btn.main", async () => {
    const said = picked() === undefined ? { text: $("#own").value } : { choice: +picked() };
    await ask(`project/${p.id}/answer`, { number: n - 1, ...said });
    if (n === total) { instead = null; sentence = ""; go("model/" + p.id); } else go(`model/${p.id}/question/${n + 1}`);
  });
}

const PILLS = { think: ["think", "Thinking"], find: ["find", "Searching"], write: ["write", "Writing"], train: ["read", "Learning"], setup: ["", ""] };

function training(p) {
  let shape = "";
  const paint = p => {
    const spent = p.steps.reduce((t, s) => t + (s.state === "later" ? 0 : s.seconds || 0), 0), share = spent / Math.max(1, spent + p.left), going = p.running && !p.problem;
    const now = p.waiting ? "Waiting for your other model to finish" : p.steps.find(s => s.state === "now");
    const left = p.waiting ? "" : `${p.left < 50 ? "" : "<span>About</span>"}<strong>${duration(p.left)}</strong><span>left${going ? "" : ", when it continues"}</span>`;
    const line = s => {
      const pill = PILLS[s.kind];
      return `<li class="${s.state === "later" ? "" : s.state}${s.state === "now" && !going ? " still" : ""}"><span class="m">${s.state === "done" ? "✓" : ""}</span><span>${esc(s.words)}${s.state === "now" ? `<small>${s.of && s.what !== "practised" ? `${s.done} of ${s.of} ${s.what}` : s.of ? pct(s.done / s.of) : ""}</small>` : ""}</span>${pill[1] && s.state !== "later" ? `<span class="pill ${pill[0]}">${pill[1]}</span>` : "<span></span>"}<span class="t">${s.state === "later" ? s.seconds >= 20 ? "about " + duration(s.seconds).replace("less than ", "") : "" : clock(s.seconds || 0)}</span></li>`;
    };
    const steps = `<ol class="steps">${p.steps.map(line).join("")}</ol>`, kind = [going, !!p.problem, !!p.waiting].join();
    if (kind !== shape) {
      shape = kind;
      draw("Training", 5, heading(p.problem ? "It stopped" : p.waiting ? "Next in line" : going ? "Making your model" : "Paused", p.problem ? "" : p.waiting ? "Your other model is being trained. This one begins by itself afterwards." : going ? "You can close this page. It carries on, also after a restart: just open the app again." : "Everything so far is saved.") +
        (p.problem ? `<p class="lead">${esc(p.problem)}</p>` : "") + `<div class="left"></div><div class="meter"><i></i></div><div id="steps"></div>` +
        `<p class="bad" role="alert" hidden></p><div class="go">${going ? '<button class="btn">Pause</button>' : `<button class="btn main">${p.problem ? "Try again" : "Continue"}</button>`}</div>`, "models");
      on(".go .btn", async b => {
        const was = b.textContent;
        b.textContent = going ? "Saving…" : "Starting…";
        try { await ask(`project/${p.id}/${going ? "pause" : "go-on"}`, {}); } catch (error) { b.textContent = was; throw error; }
        show();
      });
    }
    $(".left").innerHTML = left;
    $(".meter i").style.width = pct(share);
    $("#steps").innerHTML = steps;
    document.title = now && going && !p.waiting ? `${duration(p.left)} left · Local Decider` : "Local Decider";
  };
  paint(p);
  every(2, async alive => { const q = await ask("project/" + p.id); if (!alive()) return false; if (q.phase !== "training") { show(); return false; } paint(q); });
}

const list = (title, items) => items?.length ? `<h2>${title}</h2><ul class="plain">${items.map(i => `<li>${esc(i)}</li>`).join("")}</ul>` : "";
const VERDICT = { ready: "It can decide alone when it is sure. Check the rest.", "use with review": "Use it with a person checking the answers it is less sure of.", "not reliable": "It isn't good enough to use yet. A clearer description or a stronger teacher may help." };

function answers(p, given) {
  const names = Object.fromEntries(p.card.task.questions.map(q => [q.id, q.instructions])), many = Object.keys(given).length > 1;
  return Object.entries(given).map(([id, a]) => {
    const all = Object.entries(a.probabilities).sort((x, y) => y[1] - x[1]);
    return `<div class="answer">${many ? `<small>${esc(names[id])}</small><br>` : ""}<b>${esc(a.answer)}</b> <span class="slow">${a.needs_review ? "but check this one" : "and it's sure"}</span>${all.slice(0, 6).map(([n, x], i) => `<div class="pr${i ? "" : " top1"}"><span>${esc(n)}</span><i style="width:${Math.max(1, 100 * x)}%"></i><span>${pct(x)}</span></div>`).join("")}</div>`;
  }).join("");
}

function result(p) {
  const c = p.card, m = c.measured, right = Math.round(m.accuracy * m.n), unsure = 1 - m.alone_share, never = c.cutoffs && Object.values(c.cutoffs).some(x => x === null);
  if (!c.size) {
    draw("Finished", 6, heading("This model is from an older version", "It can't be used any more. Make it again with the same description.") + buttons("Make it again"), "models");
    return on(".btn.main", () => { sentence = p.sentence; instead = null; go("task"); });
  }
  const sure = never ? "It is never sure enough to decide alone." : unsure < .02 ? "It is nearly always sure." : `When it isn't sure it says so. That is ${unsure > .5 ? pct(unsure) + " of the time" : `1 in ${Math.round(1 / unsure)}`}, and the rest were right ${pct(m.alone_accuracy)} of the time.`;
  draw("Finished", 6, `<p class="score">${pct(m.accuracy)}</p>` + heading("right on examples it had never seen", `It got ${right} of ${m.n} right, where right means the answer its teacher gives. ${sure} ${p.changing ? "These examples were much easier than real ones, so don't rely on this score." : "On your own texts it may do worse, so try a few."}`) +
    `<p class="lead"><b style="color:var(--fg);font-weight:600">${VERDICT[c.verdict]}</b></p>` +
    (p.changing ? '<label for="text">Text</label>' : "") + `<div class="try"><input class="text" id="text" aria-label="Try it" placeholder="Type a text to try it"><button class="btn main">Try it</button></div>` +
    (p.changing ? '<label for="options">Options, one per line</label><textarea id="options" style="font-size:16px;min-height:100px"></textarea>' : "") +
    `<p class="bad" role="alert" hidden></p><div id="said" aria-live="polite"></div>
     <h2>Use it</h2><div class="rows">${p.changing ? "" : row("Many at once", "Paste a list and get the answers back", '<button class="btn small" data-go="many">Open</button>')}${row("In your own programs", "Works without the internet", '<button class="btn small" data-go="code">Show how</button>')}${row("The model itself", p.path, '<button class="btn small" id="copy">Copy</button>')}</div>
     <div class="go"><button class="link" data-go="details">See what it got wrong and how it was made</button></div>`, "models");
  $("#text").onkeydown = event => { if (event.key === "Enter") $(".btn.main").click(); };
  on("[data-go]", b => go(`model/${p.id}/${b.dataset.go}`));
  on("#copy", b => copy(b, p.path));
  on(".btn.main", async () => {
    const said = $("#said");
    said.innerHTML = `<div class="answer">${waiting("Deciding. The first time takes a little longer.")}</div>`;
    try {
      const { results: [r] } = await ask(`project/${p.id}/decide`, { texts: [$("#text").value], options: p.changing ? $("#options").value.split("\n").map(o => o.trim()).filter(Boolean) : null });
      if (r.problem) throw new Problem(r);
      said.innerHTML = answers(p, r.answers);
    } catch (error) { said.innerHTML = ""; throw error; }
  });
}

async function copy(button, text) {
  const before = button.textContent;
  try { await navigator.clipboard.writeText(text); button.textContent = "Copied"; } catch { button.textContent = "Select it and copy"; }
  setTimeout(() => { button.textContent = before; }, 1500);
}

function many(p) {
  draw("Finished", 6, heading("Many at once", "Paste your texts, one per line.") + `<textarea aria-label="Your texts, one per line" style="font-size:16px"></textarea>` + buttons("Decide") + '<div id="said" style="margin-top:28px"></div>', "model/" + p.id);
  $(".in").classList.add("wide");
  on(".btn.main", async b => {
    const mine = turn, texts = $("textarea").value.split("\n").map(t => t.trim()).filter(Boolean), rows = [], said = $("#said");
    if (!texts.length) throw new Problem({ problem: "Paste at least one text." });
    const cell = r => r.problem ? [r.problem, "", ""] : [Object.values(r.answers).map(a => a.answer).join(", "), pct(Math.min(...Object.values(r.answers).map(a => a.confidence))), Object.values(r.answers).some(a => a.needs_review) ? "check" : ""];
    try {
      for (let i = 0; i < texts.length; i += 10) {
        b.textContent = `${i} of ${texts.length}…`;
        rows.push(...(await ask(`project/${p.id}/decide`, { texts: texts.slice(i, i + 10) })).results.map((r, j) => [texts[i + j], ...cell(r)]));
        if (mine !== turn) return;
        said.innerHTML = `<table><tr><th>Text</th><th>Answer</th><th>Sure</th></tr>${rows.map(r => `<tr><td>${esc(r[0])}</td><td><b>${esc(r[1])}</b></td><td>${r[2]}${r[3] ? " · check" : ""}</td></tr>`).join("")}</table>`;
      }
    } finally {       // after a problem in the middle too: the answers so far can still be saved
      b.textContent = "Decide";
      if (mine === turn && rows.length) said.insertAdjacentHTML("beforeend", `<div class="go"><a class="btn" download="${esc(p.id)}.csv" href="${URL.createObjectURL(table(rows))}">Save as a table</a></div>`);
    }
  });
}

function table(rows) {
  // a leading = + - or @ would be run as a formula by a spreadsheet
  const field = t => `"${String(t).replace(/^([=+\-@])/, "'$1").replaceAll('"', '""')}"`;
  return new Blob(["\ufeff" + [["text", "answer", "sure", "check"], ...rows].map(r => r.map(field).join(",")).join("\r\n")], { type: "text/csv" });
}

function code(p) {
  const o = p.changing ? ' --options "first" "second"' : "", l = p.changing ? ', ["first", "second"]' : "";
  const parts = [["On the command line", `local-decider decide ${/^[\w.-]+$/.test(p.id) ? p.id : JSON.stringify(p.id)} "your text"${o}`], ["In Python", `from local_decider import load\n\nmodel = load(${JSON.stringify(p.id)})\nprint(model("your text"${l}))\n# {'answer': …, 'confidence': 0.97, 'sure': True, …}`]];
  draw("Finished", 6, heading("In your own programs", "It runs on your computer and needs no internet. It always picks one of its answers and says how sure it is.") + parts.map(([t, c], i) => `<h2>${t}</h2><button class="btn small copy" data-i="${i}">Copy</button><pre>${esc(c)}</pre>`).join(""), "model/" + p.id);
  on(".copy", b => copy(b, parts[b.dataset.i][1]));
}

function details(p) {
  const c = p.card, t = c.task;
  draw("Finished", 6, heading("How it was made", `“${t.sentence}”`) +
    (c.wrong.length ? `<h2>What it got wrong</h2><table><tr><th>Text</th><th>It said</th><th>Teacher</th></tr>${c.wrong.map(w => `<tr><td>${esc(w.text)}</td><td>${esc(w.pick)}</td><td>${esc(w.answer)}</td></tr>`).join("")}</table>` : "") +
    (t.answers?.length ? `<h2>What you told me</h2><ul class="plain">${t.answers.map(a => `<li>${esc(a.question)} <b style="color:var(--fg);font-weight:600">${esc(a.answer)}</b></li>`).join("")}</ul>` : "") + list("What I assumed", t.assumptions) + list("Rules for close calls", t.rules) +
    `<h2>Facts</h2><ul class="plain"><li>Teacher: ${esc(nice(c.lead || c.teacher))}${c.lead ? `, helped by ${esc(nice(c.teacher))}` : ""}</li><li>${c.rotation ? `${c.practice} examples, for practice and the final exam in turns` : `${c.practice} practice examples, ${c.tuning} to set it up and ${c.exam_size} for the final exam`}</li><li>${duration(60 * c.minutes)} in all</li></ul>` +
    (c.sources?.length ? `<h2>Where the real examples came from</h2><ul class="plain">${c.sources.map(d => `<li><a href="https://huggingface.co/datasets/${esc(d.id)}" target="_blank" rel="noopener noreferrer">${esc(d.id)}</a>: ${d.used} examples, licence ${esc(d.licence)}</li>`).join("")}</ul>` : "") +
    '<p class="bad" role="alert" hidden></p><div class="go"><button class="link">Delete this model</button></div>', "model/" + p.id);
  $(".in").classList.add("wide");
  on(".link", async b => { if (!b.dataset.sure) { b.dataset.sure = 1; b.textContent = "Delete it for good? Click again."; return; } await ask(`project/${p.id}/remove`, {}); go("models"); });
}

// --- which page

const PAGES = { "": models, models, where, other, computer: check, limits, teacher, connect, team, choose, task, model };

async function show() {
  const mine = ++turn, [name, ...rest] = location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
  scrollTo(0, 0);
  try { await (PAGES[name] || models)(...rest); }
  catch (error) {
    if (!(error instanceof Problem)) console.error(error);
    if (mine !== turn) return;
    if (error.said?.gone) return void setTimeout(() => mine === turn && show(), 2000);
    if ($(".bad")) { $(".wait")?.remove(); fail(error); if (!$(".go")) { $(".bad").insertAdjacentHTML("afterend", '<div class="go"><button class="btn main">Try again</button></div>'); on(".btn.main", show); } }
    else { draw("Problem", 0, heading("Something went wrong", error.message) + buttons("Try again"), "models"); on(".btn.main", show); }
  }
  if (mine === turn && document.activeElement === document.body) $("h1")?.focus({ preventScroll: true });
}

document.addEventListener("click", event => {
  const o = event.target.closest(".opt");
  if (!o) return;
  o.parentNode.querySelectorAll(".opt").forEach(x => x.setAttribute("aria-checked", x === o));
  if ($("#own")) $("#own").value = "";
});
document.addEventListener("keydown", event => {
  const o = event.target.closest?.(".opt"), step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[event.key];
  if (!o || !step) return;
  event.preventDefault();
  const list = [...o.parentNode.querySelectorAll(".opt")], next = list[(list.indexOf(o) + step + list.length) % list.length];
  next.focus(); next.click();
});
addEventListener("hashchange", show);
show();
