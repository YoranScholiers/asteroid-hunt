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

const GROUPS = [   // lead status groups (export.GROUP), most interesting first
  ["new", "Two or more nights, in no catalogue"], ["two", "Two or more nights, identified or being checked"], ["known", "Identified or reported"],
  ["single", "One night so far"], ["weak", "Weak: likely noise"], ["artefact", "Artefact"]];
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

function thumb(l, withDay) {
  const img = l.img ? `<img class=px loading=lazy alt="" src="${IMG(l.img)}">` : "";
  return `<a id="${E(l.k)}-${l.id}" href="object.html?k=${E(l.k)}&amp;id=${l.id}">${img}#${l.id} · mag ${F(l.mag)}` +
    `<br>${F(l.rate)}″/h · score ${F(l.score, 0)}<br>${withDay ? E(l.day) + " · " : ""}` +
    `<span class=${l.cls === "red" ? "red" : "mute"}>${E(l.st)}</span>` +
    (l.ev && l.ev !== "one night" ? `<br>${E(l.ev)} evidence · seen ${l.sightings}×` : "") +
    (l.same_as ? `<br>${E(l.same_as)}` : "") + `</a>`;
}

function find(f) {
  let im = f.img ? `<img class=px alt="" src="${IMG(f.img)}">` : "";
  if (im && f.href) im = `<a href="${E(f.href)}">${im}</a>`;
  const title = f.href ? `<h3><a class=plain href="${E(f.href)}">${E(f.title)}</a></h3>` : `<h3>${E(f.title)}</h3>`;
  const checks = f.checks.length ? (f.checks_text ? `<p class=small>${E(f.checks_text)}</p>` : "") +
    `<div class=checks>${f.checks.map(c => `<figure><img class=px alt="" src="${IMG(c.img)}"><figcaption>${E(c.caption)}</figcaption></figure>`).join("")}</div>` : "";
  const st = f.status.map((x, i) => i === 0 && f.red ? `<span class=red>${E(x)}</span>` : E(x)).join(" · ");
  return `<div class="find${f.dim ? " dim" : ""}">${im || "<div></div>"}<div>${title}<p>${E(f.text)}</p>${checks}` +
    `${st ? `<div class=st>${st}</div>` : ""}</div></div>`;
}

// ---- front page --------------------------------------------------------------------------------------------
async function index() {
  const [s, leads] = await Promise.all([get("data/site.json"), get("data/leads.json")]);
  const t = s.totals;
  let h = `<p class=intro>${s.intro.map(([st, x]) => st === "em" ? `<em>${E(x)}</em>` : E(x)).join("")}</p>`;
  if (s.finds.length) h += `<h2>Finds</h2><div class=finds>${s.finds.map(find).join("")}</div>`;
  if (s.also && s.also.length) h += `<p class="small mute" style="margin-top:14px">Also waiting for a second night: ` +
    s.also.map(a => a.href ? `<a href="${E(a.href)}">${E(a.text)}</a>` : E(a.text)).join(", ") + `.</p>`;
  h += `<p class="small mute">Finds are picked automatically from the evidence: how often an object was seen, on ` +
    `how many nights and in how many colours, how clearly, and how trustworthy that detector is. See ` +
    `<a href="method.html#evidence">Method</a>.</p>`;
  h += `<h2>So far</h2><div class=nums><div><b>${t.nights}</b>nights searched</div><div><b>${t.fields}</b>detector fields</div>` +
    `<div><b>${t.known}</b>known objects found again</div><div><b>${F(t.depth)}</b>deepest magnitude</div></div>`;
  h += `<h2>Nights</h2><div id=nights></div><p class='small mute'>Depth is the faintest magnitude reached in a single ` +
    `image; stacking goes about one magnitude deeper. Leads are unconfirmed detections: most are noise, and only a ` +
    `second night can confirm one. Notes are explained on the <a href='method.html'>Method</a> page. Click a column ` +
    `heading to sort.</p>`;
  const nights = [...new Set(leads.map(l => l.night))].sort().reverse();
  const hid = s.hidden || {}, nh = Object.values(hid).reduce((a, b) => a + b, 0);
  const hidWords = [[hid.single, "seen on one night only"], [hid.weak, "weak"], [hid.artefact, "flagged as image artefacts"],
    [hid.junk, "checked by eye and judged noise"]].filter(([n]) => n).map(([n, w]) => `${n} ${w}`).join(", ");
  h += `<h2 id=leads-h>Leads</h2><p class="small mute">Detections seen on two or more nights, or identified, positions ` +
    `withheld. Each image is all exposures added up along the detected motion; click one for details and every ` +
    `sighting. Red: seen on two or more nights and in no catalogue.</p>` +
    (nh ? `<p class="small mute">Not shown: ${nh} more detections (${E(hidWords)}). Most of these are noise. They ` +
      `stay in our records and come back here if they are seen on another night.</p>` : "") + `<div class=filters>` +
    `<input id=q type=search placeholder="Search: #118, 2 nights, detector 28 …" aria-label="Search leads">` +
    `<select id=fn aria-label="Night"><option value="">All nights</option>${nights.map(n => `<option value="${E(n)}">${E(leads.find(l => l.night === n).day + " " + n.slice(0, 4))}</option>`).join("")}</select>` +
    `<select id=fg aria-label="Status"><option value="">Any status</option>${GROUPS.map(([k, v]) => {
      const c = leads.filter(l => l.grp === k).length;
      return c ? `<option value="${k}">${E(v)} (${c})</option>` : "";
    }).join("")}</select>` +
    `<select id=fs aria-label="Sort">${SORTS.map(([k, v]) => `<option value="${k}">${E(v)}</option>`).join("")}</select>` +
    `</div><p id=lc class="small mute"></p><div class=thumbs id=leads></div><button class=more id=more hidden>Show more</button>`;
  if (s.links.length) h += `<h2>Seen on several nights</h2><p class='small mute'>Objects that the searches of ` +
    `different nights each found by themselves, in the right place and moving the same way. Most nights first.</p>` +
    table(["Object", "Nights", "Detections"], s.links.map(([a, b, c, href]) => [href ? `<a href="${E(href)}">${E(a)}</a>` : E(a), E(b.join(", ")), c]), {right: [2]});
  app.innerHTML = h;
  nightTable(s.nights);
  leadList(leads);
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
      ["Night", "Constellation", "Images", "Depth", "Known", "Leads", "Notes"],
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
  let shown = 48;
  // filters live in the address (#q=..&n=..&g=..&s=..), so a filtered list can be bookmarked or shared
  const fromHash = () => {
    const st = new URLSearchParams(location.hash.slice(1));
    q.value = st.get("q") || ""; fn.value = st.get("n") || ""; fg.value = st.get("g") || ""; fs.value = st.get("s") || "rank";
  };
  fromHash();
  const text = l => `#${l.id} ${l.st} ${l.ev} ${l.det} ${l.kind} ${l.day} ${l.night} ${GROUPS.find(g => g[0] === l.grp)[1]}`.toLowerCase();
  const draw = () => {
    const words = q.value.toLowerCase().split(/\s+/).filter(Boolean);
    const ls = all.filter(l => (!fn.value || l.night === fn.value) && (!fg.value || l.grp === fg.value) &&
      words.every(w => text(l).includes(w))).sort(by[fs.value] || by.rank);
    box.innerHTML = ls.slice(0, shown).map(l => thumb(l, true)).join("");
    lc.textContent = ls.length === all.length ? `${all.length} leads` : `${ls.length} of ${all.length} leads`;
    more.hidden = ls.length <= shown;
    const h = new URLSearchParams();
    if (q.value) h.set("q", q.value);
    if (fn.value) h.set("n", fn.value);
    if (fg.value) h.set("g", fg.value);
    if (fs.value !== "rank") h.set("s", fs.value);
    history.replaceState(null, "", h.toString() ? "#" + h : location.pathname + location.search);
  };
  for (const el of [q, fn, fg, fs]) el.addEventListener("input", () => { shown = 48; draw(); });
  more.onclick = () => { shown += 96; draw(); };
  // a link on this page to a filtered list (e.g. from Finds) only changes the address: apply it and go there
  window.addEventListener("hashchange", () => {
    fromHash(); shown = 48; draw();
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
  let h = `<h1>${E(n.date)}</h1><p class=mute>${E(n.where)} · ${c} search${c > 1 ? "es" : ""}${n.inst ? " · " + E(n.inst) : ""}</p>`;
  for (const s of n.searches) {
    h += `<div class=search id="${E(s.k)}"><h3>${E(s.title)}</h3><dl>${s.dl.map(([a, b]) => `<dt>${E(a)}</dt><dd>${E(b)}</dd>`).join("")}</dl>` +
      s.notes.map(([a, b]) => `<p class=small><span class=red>${E(a)}.</span> ${E(b)}</p>`).join("");
    if (s.known.length) h += `<p class="small mute" style="margin-top:22px">Known objects found again</p>` +
      table(["Object", "Mag", "″/hour", "RA°", "Dec°", "MJD"],
        s.known.map(r => [E(r[0]), F(r[1]), F(r[2]), F(r[3], 4), F(r[4], 4), F(r[5], 4)]), {right: [1, 2, 3, 4, 5], muted: [3, 4, 5]});
    if (s.leads.length) h += `<p class="small mute" style="margin-top:22px">Leads: unconfirmed, positions withheld. ` +
      `Each image is all exposures added up along the detected motion; click one for details (and every sighting, if it ` +
      `was looked for on other nights). Red: seen on two or more nights and in no catalogue.</p>` +
      `<div class=thumbs>${s.leads.map(l => thumb(l, false)).join("")}</div>`;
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
  document.title = `Lead #${o.id}, ${o.date} · Asteroid Hunt`;
  const row = r => {
    const target = r.href || (r.full ? IMG(r.full) : "");
    let img = r.img ? `<img class=px alt="" src="${IMG(r.img)}">` : "";
    if (img && target) img = `<a href="${E(target)}">${img}</a>`;
    // a look whose picture could not show anything (too shallow, mostly blanked): a plain grey box, not a picture
    if (r.grey) img = `<div class=nothing>nothing usable</div>`;
    const cap = r.grey ? r.cap.concat([`picture not shown: ${r.grey}`]) : r.cap;
    return `<div class=pair><b>${E(r.day)}</b><figure>${img}<figcaption>${cap.map(E).join("<br>")}` +
      `${r.link ? `<br><a href="${E(r.link.href)}">${E(r.link.text)}</a>` : ""}</figcaption></figure></div>`;
  };
  app.innerHTML = `<h1>Lead #${o.id}</h1><p class=mute><a href="night.html?d=${E(o.night)}#${E(o.k)}-${o.id}">` +
    `${E(o.date)}</a> · ${E(o.kind)} search · position withheld until confirmed</p>` +
    (o.same ? `<p>The same object as <a href="${E(o.same.href)}">lead #${o.same.id} of ${E(o.same.day)}</a>, ` +
      `found here again by that lead's follow-up.</p>` : "") +
    (o.also && o.also.length ? `<p>Also found by the search of another night: ` + o.also.map(x =>
      `<a href="${E(x.href)}">lead #${x.id} of ${E(x.day)}</a>`).join(", ") + ` (the same object).</p>` : "") +
    `<dl>${o.dl.map(([a, b]) => `<dt>${E(a)}</dt><dd>${E(b)}</dd>`).join("")}</dl>` +
    `<h2>Every sighting</h2><p class="small mute">In date order. Each picture is many exposures of one night added ` +
    `up along the object's motion, so it shows as a dot. On other nights we look where its motion says it should ` +
    `be, in the same way. "Signal 20 times the noise" means a clear detection; about 5 is the edge of the noise. ` +
    `Click a picture for the details (left: the added-up image, right: how strongly each nearby spot responds).</p>` +
    `<div class="pairs col">${o.rows.map(row).join("")}</div>`;
}

({index, night, object})[app.dataset.page]().catch(e => {
  app.innerHTML = `<p class=mute>Could not load the results (${E(e.message)}). Please try again later.</p>`;
});
