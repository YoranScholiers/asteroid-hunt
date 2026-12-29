// Asteroid Hunt public site: draws the pages from data/*.json (written by `python -m hunt export-site`).
// Plain browser JavaScript, no libraries, no requests to anything but this site. Every text from the data is
// escaped before it goes into the page.
"use strict";

const E = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const F = (x, d = 1) => (x === null || x === undefined || !isFinite(x)) ? "" : Number(x).toFixed(d);
const app = document.getElementById("app");
// Image address with a version: raise IMGV to make browsers and the CDN fetch every image again (e.g. after a
// "not found" got cached while the site was still being copied)
const IMGV = 2;
const IMG = name => `img/${encodeURIComponent(name)}?v=${IMGV}`;
const param = k => new URLSearchParams(location.search).get(k) || "";

const GROUPS = [   // lead status groups (export.GROUP), for the search filter
  ["new", "Two or more nights, in no catalogue"], ["two", "Two or more nights, identified or being checked"], ["known", "Identified or reported"],
  ["single", "One night so far"], ["weak", "Weak: likely noise"], ["artefact", "Artefact"]];
const PLAIN = [    // the front page's groups (export._plain)
  ["new", "In no catalogue so far", "Seen on two or more nights. Nobody has them on a list yet, as far as we can tell."],
  ["check", "Lookup not finished", "A catalogue didn't answer, so we can't say yet whether these are new."],
  ["seen", "Others saw these too", "Someone else sent these in, or probably did. Our nights add to theirs."],
  ["known", "Known asteroids", "Already in the catalogues, or probably. Finding them shows the search works."]];
const MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");
const TYPES = [["", "Everything"], ["asteroids", "Asteroids"], ["distant objects", "Distant objects"]];
const EV = {strong: "Strong. It was clear on more than one night, and separate searches or colours agree.",
  good: "Good. It was found again on another night.", weak: "Weak. The nights fit together, but it still needs a closer look.",
  "one night": "Only seen on one night, so it may still be noise."};
const EVS = ["strong", "good", "weak", "one night"];
const SORTS = [["rank", "Most interesting first"], ["nights", "Most nights"], ["certain", "Most certain"], ["seen", "Most sightings"], ["score", "Highest score"], ["bright", "Brightest"],
  ["fast", "Fastest"], ["new", "Newest night"]];

async function get(path) {
  const r = await fetch(path, {cache: "no-cache"});
  if (!r.ok) throw new Error(r.status === 404 ? "not found" : `HTTP ${r.status}`);
  return r.json();
}

function fail(msg) {
  app.innerHTML = `<h1>Not found</h1><p class=mute>${E(msg)} <a href="index.html">Back to the results</a>.</p>`;
}

function table(heads, rows, {right = [], muted = [], sortable = false} = {}) {
  const cls = i => [right.includes(i) ? "r" : "", muted.includes(i) ? "m" : "", sortable ? "s" : ""].join(" ").trim();
  return `<table><thead><tr>${heads.map((h, i) => `<th class="${cls(i)}" data-i="${i}">${E(h)}</th>`).join("")}</tr></thead>` +
    `<tbody>${rows.map(r => `<tr>${r.map((c, i) => `<td class="${cls(i).replace("s", "").trim()}">${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

const nn = n => `${n} night${n === 1 ? "" : "s"}`;
const dots = n => `<span class=dots aria-hidden=true>${[0, 1, 2, 3].map(i => `<i class="${i < n ? "" : "o"}"></i>`).join("")}</span>`;
const px = (name, alt = "", cls = "px") => name ? `<img class="${cls}" loading=lazy alt="${E(alt)}" src="${IMG(name)}">` : "<span></span>";
const objHref = l => `object.html?k=${encodeURIComponent(l.k)}&amp;id=${l.id}`;

function thumb(l) {        // on a night's page; its id is the address that older links point at
  return `<a id="${E(l.k)}-${l.id}" href="${objHref(l)}">${px(l.img)}#${l.id} · ${nn(l.nights)}<br>` +
    `<span class="${l.p === "new" || l.p === "ours" ? "red" : ""}">${E(l.w)}</span>${l.same_as ? `<br>${E(l.same_as)}` : ""}</a>`;
}

function row(l, inGroup) {
  const what = l.kind === "asteroids" ? "Asteroid" : "Distant object";
  const extra = l.same_as ? `same object as ${l.same_as.replace("= ", "")}` : l.p === "new" ? (l.ev === "weak" ? "needs a closer look" : "") :
    inGroup === true && l.p === "check" ? "" : l.w;
  return `<a class="row${l.p === "ours" ? " ours" : ""}" href="${objHref(l)}">${px(l.pic)}<span><b>${E(l.where)}, ${E(l.day)} ${E(l.night.slice(0, 4))}</b>` +
    `<span class="mute small">${what} #${l.id}${extra ? " · " + E(extra) : ""}</span></span><span class=n>${dots(l.nights)}<br>${nn(l.nights)}</span></a>`;
}

// ---- front page --------------------------------------------------------------------------------------------
async function index() {
  const [s, leads] = await Promise.all([get("data/site.json"), get("data/leads.json")]);
  const hid = s.hidden || {}, nh = Object.values(hid).reduce((a, b) => a + b, 0);
  const objs = leads.filter(l => !l.same);
  // what is folded open, the chosen type and the place on the page survive a visit to an object and back
  const st = Object.assign({type: "", open: {}, y: 0}, history.state);
  const save = () => { try { history.replaceState({...st, y: scrollY}, ""); } catch (e) { /* only a convenience */ } };
  app.innerHTML = `<p class=intro>${s.intro.map(([c, x]) => c === "em" ? `<em>${E(x)}</em>` : E(x)).join("")}</p>` +
    s.finds.map(f => `<a class="star ours" href="${E(f.href || "#")}">${px(f.img, f.title)}<span><span class="red small">${E(f.status.join(" · "))}</span>` +
      `<h2>${E(f.title)}</h2><span class=mute>${f.where ? `${E(f.where)}, ${E(f.year)} &nbsp;${dots(f.nights)} ${nn(f.nights)}` : ""}</span></span></a>`).join("") +
    `<div class=chips role=group aria-label="Type of object">${TYPES.map(([k, t]) => `<button data-type="${k}">${t}</button>`).join("")}</div><div id=groups></div>` +
    (s.also && s.also.length ? `<p class="small mute">Seen on one night, waiting for a second: ` +
      s.also.map(a => a.href ? `<a href="${E(a.href)}">${E(a.text)}</a>` : E(a.text)).join(", ") + `.</p>` : "") +
    (nh ? `<p class="small mute">Not shown: ${nh.toLocaleString("en")} more dots. Most are noise, seen on one night only or judged noise by eye. ` +
      `They come back here if they turn up on another night.</p>` : "") +
    `<h2 id=leads-h>Search everything</h2><div class=filters>` +
    `<input id=q type=search placeholder="Number, date or name" aria-label="Search">` +
    `<select id=fn aria-label="Night"><option value="">All nights</option>${[...new Set(leads.map(l => l.night))].sort().reverse().map(n =>
      `<option value="${E(n)}">${E(leads.find(l => l.night === n).day + " " + n.slice(0, 4))}</option>`).join("")}</select>` +
    `<select id=fg aria-label="Status"><option value="">Any status</option>${GROUPS.map(([k, v]) => {
      const c = leads.filter(l => l.grp === k).length;
      return c ? `<option value="${k}">${E(v)} (${c})</option>` : "";
    }).join("")}</select>` +
    `<select id=fs aria-label="Sort">${SORTS.map(([k, v]) => `<option value="${k}">${E(v)}</option>`).join("")}</select>` +
    `</div><p id=lc class="small mute" role=status></p><div id=leads></div><button class=more id=more hidden>Show more</button>`;
  const by = (a, b) => b.nights - a.nights || EVS.indexOf(a.ev) - EVS.indexOf(b.ev) || b.sightings - a.sightings || (b.score ?? 0) - (a.score ?? 0);
  const draw = () => {
    document.querySelectorAll(".chips button").forEach(b => b.setAttribute("aria-pressed", b.dataset.type === st.type));
    document.getElementById("groups").innerHTML = PLAIN.map(([g, t, about]) => {
      const a = objs.filter(l => l.p === g && (!st.type || l.kind === st.type)).sort(by), n = st.open[g] ? a.length : 6;
      return a.length ? `<section class=sec><h2>${t} (${a.length})</h2><p class="mute small">${about}</p>${a.slice(0, n).map(l => row(l, true)).join("")}` +
        (a.length > n ? `<button class=more data-open="${g}">Show all ${a.length}</button>` : "") + `</section>` : "";
    }).join("");
  };
  app.addEventListener("click", e => {
    const b = e.target.closest("button");
    if (b && "type" in b.dataset) { st.type = b.dataset.type; draw(); save(); }
    if (b && b.dataset.open) { st.open[b.dataset.open] = 1; draw(); save(); }
  });
  addEventListener("pagehide", save);
  app.addEventListener("click", e => { if (e.target.closest("a")) save(); }, true);
  draw();
  leadList(leads);
  if (st.y && location.hash.length < 2) scrollTo(0, st.y);
}

// ---- all nights ----------------------------------------------------------------------------------------------
async function nights() {
  const s = await get("data/site.json"), t = s.totals;
  app.innerHTML = `<h1>Nights we searched</h1><p class=mute>Each night is a set of photos of one patch of sky, from a public archive.</p>` +
    `<div class=nums style="margin:26px 0 34px"><div><b>${t.nights}</b>nights searched</div><div><b>${t.fields}</b>patches of sky</div>` +
    `<div><b>${t.known}</b>known asteroids found again</div><div><b>${F(t.depth)}</b>faintest magnitude in one photo</div></div>` +
    `<div id=nights class=scroll></div><p class="small mute">A higher magnitude is fainter. Adding the photos up goes about one magnitude ` +
    `deeper still. "Dots" are unconfirmed: most are noise. The notes are explained under <a href="method.html">How it works</a>. ` +
    `Tap a column heading to sort.</p>` +
    (s.links.length ? `<h2>Found by the searches of several nights</h2><p class="small mute">Objects that the searches of ` +
      `different nights each found by themselves, in the right place and moving the same way. Most nights first.</p><div class=scroll id=links></div>` : "");
  nightTable(s.nights);
  const list = n => {
    document.getElementById("links").innerHTML = table(["Object", "Nights", "Times"], s.links.slice(0, n).map(([a, b, c, href]) => [href ? `<a href="${E(href)}">${E(a)}</a>` : E(a), E(b.join(", ")), c]), {right: [2]}) +
      (s.links.length > n ? `<button class=more>Show all ${s.links.length}</button>` : "");
    const b = document.querySelector("#links button");
    if (b) b.onclick = () => list(s.links.length);
  };
  if (s.links.length) list(15);
}

function nightTable(rows) {
  const cols = ["date", "where", "images", "depth", "known", "leads", "notes"];
  let key = "d", dir = -1;
  const draw = () => {
    const rs = [...rows].sort((a, b) => {
      const x = key === "date" ? a.d : a[key], y = key === "date" ? b.d : b[key];
      return (x > y ? 1 : x < y ? -1 : 0) * dir;
    });
    document.getElementById("nights").innerHTML = table(
      ["Night", "Constellation", "Photos", "Faintest", "Known", "Dots", "Notes"],
      rs.map(n => [`<a href="night.html?d=${E(n.d)}">${E(n.date)}</a>`, E(n.where), n.images, F(n.depth), n.known,
        n.leads, E(n.notes.join(", "))]), {right: [2, 3, 4, 5], muted: [6], sortable: true});
    document.querySelectorAll("#nights th").forEach(th => th.onclick = () => {
      const k = cols[+th.dataset.i];
      dir = k === key ? -dir : (["where", "notes"].includes(k) ? 1 : -1);
      key = k;
      draw();
    });
  };
  draw();
}

function leadList(all) {
  const q = document.getElementById("q"), fn = document.getElementById("fn"), fg = document.getElementById("fg"),
    fs = document.getElementById("fs"), box = document.getElementById("leads"), more = document.getElementById("more"),
    lc = document.getElementById("lc");
  const rank = Object.fromEntries(GROUPS.map(([k], i) => [k, i]));
  const by = {
    rank: (a, b) => rank[a.grp] - rank[b.grp] || b.nights - a.nights || b.night.localeCompare(a.night) || (b.score ?? 0) - (a.score ?? 0),
    nights: (a, b) => b.nights - a.nights || EVS.indexOf(a.ev) - EVS.indexOf(b.ev) || (b.score ?? 0) - (a.score ?? 0),
    score: (a, b) => (b.score ?? 0) - (a.score ?? 0),
    certain: (a, b) => EVS.indexOf(a.ev) - EVS.indexOf(b.ev) || b.sightings - a.sightings || (b.score ?? 0) - (a.score ?? 0),
    seen: (a, b) => b.sightings - a.sightings || EVS.indexOf(a.ev) - EVS.indexOf(b.ev) || (b.score ?? 0) - (a.score ?? 0),
    bright: (a, b) => (a.mag ?? 99) - (b.mag ?? 99),
    fast: (a, b) => (b.rate ?? 0) - (a.rate ?? 0),
    new: (a, b) => b.night.localeCompare(a.night) || rank[a.grp] - rank[b.grp] || (b.score ?? 0) - (a.score ?? 0)};
  let shown = 24;
  // filters live in the address (#q=..&n=..&g=..&s=..), so a filtered list can be bookmarked or shared
  const fromHash = () => {
    const st = new URLSearchParams(location.hash.slice(1));
    q.value = st.get("q") || ""; fn.value = st.get("n") || ""; fg.value = st.get("g") || ""; fs.value = st.get("s") || "rank";
  };
  fromHash();
  const text = l => `#${l.id} ${l.w} ${l.where} ${l.st} ${l.ev} ${l.det} ${l.kind} ${l.day} ${l.night} ${GROUPS.find(g => g[0] === l.grp)[1]}`.toLowerCase();
  const draw = () => {
    const words = q.value.toLowerCase().split(/\s+/).filter(Boolean);
    const ls = all.filter(l => (!fn.value || l.night === fn.value) && (!fg.value || l.grp === fg.value) &&
      words.every(w => text(l).includes(w))).sort(by[fs.value] || by.rank);
    const on = words.length || fn.value || fg.value || fs.value !== "rank";      // nothing asked: the groups above are the list
    box.innerHTML = on ? ls.slice(0, shown).map(l => row(l)).join("") : "";
    lc.textContent = on ? `${ls.length} of ${all.length} sightings by our searches. One object can be in here once per night.` : "";
    more.hidden = !on || ls.length <= shown;
    const h = new URLSearchParams();
    if (q.value) h.set("q", q.value);
    if (fn.value) h.set("n", fn.value);
    if (fg.value) h.set("g", fg.value);
    if (fs.value !== "rank") h.set("s", fs.value);
    history.replaceState(history.state, "", h.toString() ? "#" + h : location.pathname + location.search);
  };
  for (const el of [q, fn, fg, fs]) el.addEventListener("input", () => { shown = 24; draw(); });
  more.onclick = () => { shown += 48; draw(); };
  // a link on this page to a filtered list (e.g. from Finds) only changes the address: apply it and go there
  window.addEventListener("hashchange", () => {
    fromHash(); shown = 24; draw();
    document.getElementById("leads-h").scrollIntoView({block: "start"});
  });
  draw();
  if (location.hash.length > 1) document.getElementById("leads-h").scrollIntoView({block: "start"});
}

// ---- one night -----------------------------------------------------------------------------------------------
async function night() {
  const d = param("d");
  if (!/^\d{4}-\d{2}-\d{2}$/.test(d)) return fail("No such night.");
  let n;
  try { n = await get(`data/nights/${d}.json`); } catch (e) { return fail("No results for this night."); }
  document.title = `${n.date} · Asteroid Hunt`;
  const c = n.searches.length;
  let h = `<a class=back href="nights.html">← All nights</a><h1>${E(n.date)}</h1><p class=mute>${E(n.where)} · ${c} search${c > 1 ? "es" : ""}${n.inst ? " · " + E(n.inst) : ""}</p>`;
  for (const s of n.searches) {
    h += `<div class=search id="${E(s.k)}"><h3>${E(s.title)}</h3><dl>${s.dl.map(([a, b]) => `<dt>${E(a)}</dt><dd>${E(b)}</dd>`).join("")}</dl>` +
      s.notes.map(([a, b]) => `<p class=small><span class=red>${E(a)}.</span> ${E(b)}</p>`).join("");
    if (s.known.length) h += `<p class="small mute" style="margin-top:22px">Known objects found again</p>` +
      `<div class=scroll>` + table(["Object", "Mag", "″/hour", "RA°", "Dec°", "MJD"],
        s.known.map(r => [E(r[0]), F(r[1]), F(r[2]), F(r[3], 4), F(r[4], 4), F(r[5], 4)]), {right: [1, 2, 3, 4, 5], muted: [3, 4, 5]}) + `</div>`;
    if (s.leads.length) h += `<p class="small mute" style="margin-top:22px">Unconfirmed dots, positions withheld. ` +
      `Each image is all exposures added up along the detected motion; click one for details (and every sighting, if it ` +
      `was looked for on other nights). Red: seen on two or more nights and in no catalogue.</p>` +
      `<div class=thumbs>${s.leads.map(l => thumb(l)).join("")}</div>`;
    if (s.hidden) h += `<p class="small mute">${s.hidden} more detection${s.hidden > 1 ? "s" : ""} from this search ` +
      `not shown: seen on one night only, weak or artefacts. Most are noise; they come back if seen on another night.</p>`;
    if (s.pairs.length) h += `<p class="small mute" style="margin-top:22px">Looked for on another night: where each ` +
      `lead should be, given its motion (it may have moved onto a neighbouring detector). Found again on a second ` +
      `night is the strongest sign that a lead is real.</p><div class=pairs>` + s.pairs.map(p =>
        `<div class=pair><a href="#${E(s.k)}-${p.id}"><b>#${p.id}</b></a><figure><img class=px alt="" src="${IMG(p.a)}">` +
        `<figcaption>${E(p.cap0)}</figcaption></figure><figure><img class=px alt="" src="${IMG(p.b)}">` +
        `<figcaption>${E(p.cap1)}${p.same ? "<br>" + E(p.same) : ""}</figcaption></figure></div>`).join("") + `</div>`;
    h += `</div>`;
  }
  app.innerHTML = h;
  const mark = () => {     // the page is drawn after loading, so point at the lead in the address by hand
    document.querySelectorAll(".hl").forEach(x => x.classList.remove("hl"));
    const el = location.hash.length > 1 && document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (el) { el.classList.add("hl"); el.scrollIntoView({block: "center"}); }
  };
  window.addEventListener("hashchange", mark);
  mark();
}

// ---- one lead ------------------------------------------------------------------------------------------------
async function object() {
  const k = param("k"), id = param("id");
  if (!/^[0-9a-f]{10}$/.test(k) || !/^\d{1,6}$/.test(id)) return fail("No such lead.");
  let o;
  try { o = await get(`data/objects/${k}-${id}.json`); } catch (e) { return fail("This lead is not (or no longer) on the site."); }
  const ours = o.p === "ours", story = o.story, what = o.kind === "asteroids" ? "Asteroid" : "Distant object";
  document.title = `#${o.id}, ${o.date} · Asteroid Hunt`;
  const look = r => {
    const target = r.href || (r.full ? IMG(r.full) : "");
    let img = r.img ? `<img class=px alt="" src="${IMG(r.img)}">` : "";
    if (img && target) img = `<a href="${E(target)}">${img}</a>`;
    // a look whose picture could not show anything (too shallow, mostly blanked): a plain grey box, not a picture
    if (r.grey) img = `<div class=nothing>nothing usable</div>`;
    const cap = r.grey ? r.cap.concat([`picture not shown: ${r.grey}`]) : r.cap;
    return `<div class=pair><b>${E(r.day)}</b><figure>${img}<figcaption>${cap.map(E).join("<br>")}` +
      `${r.link ? `<br><a href="${E(r.link.href)}">${E(r.link.text)}</a>` : ""}</figcaption></figure></div>`;
  };
  const fainter = Math.pow(10, .4 * (o.mag - 6)) / 1e6, hours = 1865 / o.rate;       // naked eye: 6th magnitude; full Moon: 1865″
  const facts = [["Is it real?", EV[o.ev]]];
  if (o.mag > 12) facts.push(["How faint", `Magnitude ${F(o.mag)}, about ${fainter < 10 ? F(fainter) : Math.round(fainter)} million times fainter than the eye can see`]);
  if (o.rate) facts.push(["How fast", `${F(o.rate)}″ per hour. It needs ${hours > 72 ? Math.round(hours / 24) + " days" : Math.round(hours) + " hours"} to cross the width of the full Moon`]);
  facts.push(["Position", "Kept private until it is confirmed"]);
  const days = [...new Set(o.dates)].map(d => `${+d.slice(8, 10)} ${MONTHS[d.slice(5, 7) - 1]} ${d.slice(0, 4)}`);
  app.innerHTML = `<a class=back href="index.html">← All objects</a><div class="obj${ours ? " ours" : ""}"><div>${px(o.pic, "The clearest added-up photo", "px main")}` +
    `<p class="small mute" style="margin-top:8px">The clearest picture: many photos of one night, added up along its path. The dot in the middle is the object.</p></div>` +
    `<div><span class="badge${ours ? " red" : ""}">${E(o.w)}</span><h1>${story ? E(story.title) : `${what} in ${E(o.where)}`}</h1>` +
    `<p class=mute>#${o.id} of <a href="night.html?d=${E(o.night)}#${E(o.k)}-${o.id}">${E(o.date)}</a>${story ? ` · ${E(story.status.join(" · "))}` : ""}</p>` +
    `<p>Seen on ${nn(o.nights)}: ${E(days.join(", "))}. &nbsp;${dots(o.nights)}</p>` +
    (o.same ? `<p>The same object as <a href="${E(o.same.href)}">#${o.same.id} of ${E(o.same.day)}</a>, found again here.</p>` : "") +
    (o.also && o.also.length ? `<p>Our search of another night found it too: ` + o.also.map(x =>
      `<a href="${E(x.href)}">#${x.id} of ${E(x.day)}</a>`).join(", ") + `.</p>` : "") +
    `<div class=strip>${o.pics.map(([d, im, sn]) => `<div>${px(im, "Photo of " + d)}<span>${E(d)}${sn ? `<br>${sn}× the noise` : ""}</span></div>`).join("")}` +
    `${o.colour ? `<div>${px(o.colour, "Colour picture")}<span>In colour</span></div>` : ""}</div>` +
    `<dl class=facts>${facts.map(([a, b]) => `<dt>${a}</dt><dd>${E(b)}</dd>`).join("")}</dl></div></div>` +
    (story ? `<h2>What we know</h2><p>${E(story.text)}</p>` + (story.checks.length ? `<p>${E(story.checks_text)}</p><div class=checks>${story.checks.map(c =>
      `<figure>${px(c.img)}<figcaption>${E(c.caption)}</figcaption></figure>`).join("")}</div>` : "") : "") +
    `<h2>The measurements</h2><dl>${o.dl.map(([a, b]) => `<dt>${E(a)}</dt><dd>${E(b)}</dd>`).join("")}</dl>` +
    `<h2>Every sighting</h2><p class="small mute">In date order. Each picture is many exposures of one night added ` +
    `up along the object's motion, so it shows as a dot. On other nights we look where its motion says it should ` +
    `be, in the same way. "Signal 20 times the noise" means a clear detection; about 5 is the edge of the noise. ` +
    `Click a picture for the details (left: the added-up image, right: how strongly each nearby spot responds).</p>` +
    `<div class="pairs col">${o.rows.map(look).join("")}</div>`;
}

({index, nights, night, object})[app.dataset.page]().catch(e => {
  app.innerHTML = `<p class=mute>Could not load the results (${E(e.message)}). Please try again later.</p>`;
});
