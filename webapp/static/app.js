"use strict";
const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v; else if (k === "text") e.textContent = v; else e.setAttribute(k, v);
  }
  for (const k of kids) if (k != null) e.append(k);
  return e;
};

let weergave = "foto";
let huidigeTaak = null, pollTimer = null, gekozenBeeld = "herkend.jpg", zelfGekozen = false;

async function api(pad, opties = {}) {
  const r = await fetch(pad, opties);
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.fout || `fout ${r.status}`);
  return d;
}

// -- status en bibliotheek ---------------------------------------------------
function toonStatus(s) {
  const v = $("#verbinding");
  v.replaceChildren();
  if (s.offline) {
    v.append(el("span", { class: "punt uit" }), "Offline: testbibliotheek (geen Supabase in .env)");
    v.title = s.env_gevonden ? `Gelezen: ${s.env_pad}, maar SUPABASE_URL is leeg` : `Niet gevonden: ${s.env_pad}`;
  } else if (s.aangemeld) {
    v.append(el("span", { class: "punt" }), `Supabase: ${s.klant ? s.klant.naam : "?"} · ${s.service ? "service-role key" : s.email}`);
    if (!s.service) {
      const b = el("button", { class: "licht", text: "Afmelden" });
      b.onclick = async () => toonStatus(await api("/api/afmelden", { method: "POST" }));
      v.append(b);
    }
  }
  $("#aanmelden").hidden = !!s.aangemeld;
  $("#weergaven").hidden = !s.aangemeld;
  $("#werk").hidden = !s.aangemeld || weergave !== "foto";
  $("#dxfwerk").hidden = !s.aangemeld || weergave !== "dxf";
  if (typeof toonDxfStatus === "function") toonDxfStatus(s);
  if (s.fout && !s.aangemeld) { $("#aanmeldfout").textContent = s.fout; $("#aanmeldfout").hidden = false; }

  $("#klant").textContent = s.klant ? `· ${s.klant.naam}` : "";
  const lijst = el("ul", { class: "biblijst" });
  for (const p of s.bibliotheek) {
    const cls = p.vector === "actueel" ? "goed" : "let";
    const badge = s.offline ? el("span", { class: "badge", text: "lokaal" })
      : el("span", { class: `badge ${cls}`, text: `vector ${p.vector}` });
    lijst.append(el("li", {},
      el("span", { class: "art", text: p.artikelnummer + (p.variant ? ` (${p.variant})` : "") }), badge,
      el("span", { class: "info", text: `${p.omschrijving || "-"} · ${p.maat} · ${p.kamers} kamers${p.polyamide ? " · polyamide" : ""}` })));
  }
  if (!s.bibliotheek.length) lijst.append(el("li", { class: "info", text: "Geen profielen gevonden voor deze klant." }));
  for (const f of s.bibliotheek_fouten || []) lijst.append(el("li", { class: "info fout", text: f }));
  $("#bibliotheek").replaceChildren(lijst);
  $("#bewaarvak").hidden = !s.te_bewaren;
  $("#bewaartekst").textContent = `${s.te_bewaren} profiel(en) zonder actuele vector in Supabase. Die worden nu lokaal vergeleken; bewaar ze om ze via de zoekindex te vinden (beheerder of service-role key).`;
  $("#herlaadknop").hidden = !!s.offline;

  const vorige = $("#vorige");
  vorige.replaceChildren();
  const fototaken = s.taken.filter((t) => t.soort !== "dxf");
  for (const t of fototaken) {
    const li = el("li", {}, el("span", { text: t.titel }), el("span", { class: `badge ${t.status}`, text: t.status }));
    li.onclick = () => volg(t.id);
    vorige.append(li);
  }
  $("#vorigevak").hidden = !fototaken.length;
}

function kiesWeergave(w) {
  weergave = w;
  for (const b of document.querySelectorAll("#weergaven button")) b.setAttribute("aria-selected", String(b.dataset.weergave === w));
  $("#werk").hidden = w !== "foto";
  $("#dxfwerk").hidden = w !== "dxf";
}
for (const b of document.querySelectorAll("#weergaven button")) b.onclick = () => kiesWeergave(b.dataset.weergave);

async function ververs() { toonStatus(await api("/api/status")); }

$("#aanmeldform").onsubmit = async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  $("#aanmeldfout").hidden = true;
  try {
    toonStatus(await api("/api/aanmelden", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: f.get("email"), wachtwoord: f.get("wachtwoord") }) }));
  } catch (err) { $("#aanmeldfout").textContent = err.message; $("#aanmeldfout").hidden = false; }
};

$("#bewaarknop").onclick = async () => {
  const m = $("#bibmelding");
  try {
    const s = await api("/api/bibliotheek/bewaar", { method: "POST" });
    toonStatus(s); m.textContent = s.meldingen.join(" · "); m.className = "uitleg";
  } catch (err) { m.textContent = err.message; m.className = "uitleg fout"; }
  m.hidden = false;
};
$("#herlaadknop").onclick = async () => {
  try { toonStatus(await api("/api/bibliotheek/herladen", { method: "POST" })); }
  catch (err) { $("#bibmelding").textContent = err.message; $("#bibmelding").hidden = false; }
};

// -- opladen ------------------------------------------------------------------
const zone = $("#sleepzone");
$("#frontaal").onchange = () => {
  const f = $("#frontaal").files[0];
  if (!f) return;
  const img = $("#voorbeeld");
  img.src = URL.createObjectURL(f); img.hidden = false; $("#sleeptekst").hidden = true;
};
["dragenter", "dragover"].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => zone.addEventListener(t, () => zone.classList.remove("over")));
zone.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files.length) { $("#frontaal").files = e.dataTransfer.files; $("#frontaal").onchange(); }
});

$("#uploadform").onsubmit = async (e) => {
  e.preventDefault();
  const knop = $("#herkenknop");
  knop.disabled = true; knop.textContent = "Opladen…";
  try {
    const d = await api("/api/herken", { method: "POST", body: new FormData(e.target) });
    volg(d.taak);
  } catch (err) { alertFout(err.message); }
  finally { knop.disabled = false; knop.textContent = "Herkennen"; }
};

$("#demoform").onsubmit = async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const knop = e.target.querySelector("button");
  knop.disabled = true;
  try {
    const d = await api("/api/demo", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ aantal: +f.get("aantal"), volledige_set: !!f.get("volledige_set"), seed: Math.floor(Math.random() * 1000) }) });
    volg(d.taak);
  } catch (err) { alertFout(err.message); }
  finally { knop.disabled = false; }
};

function alertFout(tekst) {
  $("#leeg-vak").hidden = true; $("#stappenvak").hidden = false;
  $("#taakfout").textContent = tekst; $("#taakfout").hidden = false;
}

// -- volgen -------------------------------------------------------------------
function volg(id) {
  huidigeTaak = id;
  gekozenBeeld = "herkend.jpg";
  zelfGekozen = false;
  clearTimeout(pollTimer);
  poll();
}

async function poll() {
  const id = huidigeTaak;
  let t;
  try { t = await api(`/api/taak/${id}`); } catch (err) { alertFout(err.message); return; }
  if (id !== huidigeTaak) return;
  toonTaak(t);
  if (t.status === "bezig" || t.status === "wacht") pollTimer = setTimeout(poll, 600);
  else ververs();
}

const STATUSTEKST = { wacht: "wacht", bezig: "bezig", klaar: "klaar", fout: "fout", overgeslagen: "overgeslagen" };

function toonTaak(t) {
  $("#leeg-vak").hidden = true;
  $("#stappenvak").hidden = false;
  $("#taaktitel").textContent = `· ${t.titel}`;
  const b = $("#taakstatus");
  b.className = `badge ${t.status}`;
  b.textContent = t.status === "bezig" ? `bezig · ${t.duur} s` : `${STATUSTEKST[t.status]} · ${t.duur} s`;
  $("#taakfout").hidden = !t.fout;
  $("#taakfout").textContent = t.fout || "";

  const ol = $("#stappen");
  const open = new Set([...ol.querySelectorAll("details[open]")].map((d) => d.dataset.stap));
  ol.replaceChildren();
  for (const s of t.stappen) {
    const li = el("li", { class: `stap ${s.status}` });
    li.append(el("div", { class: "titel" }, el("span", { text: s.titel }),
      el("span", { class: "duur", text: s.duur != null ? `${s.duur} s` : STATUSTEKST[s.status] })));
    if (s.regels.length) {
      li.append(el("div", { class: "laatste", text: s.regels[s.regels.length - 1] }));
      if (s.regels.length > 1) {
        const d = el("details", {}, el("summary", { text: `alle ${s.regels.length} meldingen` }),
          el("ul", {}, ...s.regels.map((r) => el("li", { text: r }))));
        d.dataset.stap = s.id;
        if (open.has(s.id)) d.open = true;
        li.append(d);
      }
    }
    ol.append(li);
  }
  toonResultaat(t);
}

function toonResultaat(t) {
  const vak = $("#resultaatvak");
  if (!t.beelden.length && !t.resultaat) { vak.hidden = true; return; }
  vak.hidden = false;
  const r = t.resultaat;

  // beelden
  const namen = t.beelden.map((b) => b.naam);
  if (!zelfGekozen || !namen.includes(gekozenBeeld)) {
    gekozenBeeld = ["herkend.jpg", "segmenten.png", "foto.jpg"].find((n) => namen.includes(n)) || namen[0];
  }
  const tabs = $("#beeldtabs");
  tabs.replaceChildren();
  const volgorde = ["herkend.jpg", "foto.jpg", "segmenten.png", "dxf_tekening.png", "dxf_rest.png"];
  for (const b of [...t.beelden].sort((a, c) => volgorde.indexOf(a.naam) - volgorde.indexOf(c.naam))) {
    const k = el("button", { role: "tab", "aria-selected": String(b.naam === gekozenBeeld), text: b.titel });
    k.onclick = () => { gekozenBeeld = b.naam; zelfGekozen = true; toonResultaat(t); };
    tabs.append(k);
  }
  const src = `/api/taak/${t.id}/beeld/${gekozenBeeld}`;
  if (gekozenBeeld && !$("#beeld").src.endsWith(src)) $("#beeld").src = src;

  const tb = $("#profieltabel tbody");
  tb.replaceChildren();
  const dt = $("#detailtabel tbody");
  dt.replaceChildren();
  $("#opmerking").hidden = !(r && r.opmerking);
  $("#opmerking").textContent = r && r.opmerking ? r.opmerking : "";
  $("#profieltabel").hidden = !(r && r.profielen.length);
  $("#detailvak").hidden = !(r && r.plaatsingen.length);
  if (!r) { $("#samenvatting").textContent = "bezig…"; return; }

  const totaal = r.profielen.reduce((a, p) => a + p.aantal, 0);
  $("#samenvatting").textContent = r.schaal
    ? `${totaal} profiel(en), ${r.profielen.length} artikel(s) · schaal ${r.schaal} px/mm · niet verklaard ${r.niet_verklaard_mm2} mm²`
    : "";
  for (const p of r.profielen) {
    const dxf = p.dxf_url ? el("a", { href: p.dxf_url, target: "_blank", text: p.dxf || "DXF" }) : el("span", { class: "klein", text: p.dxf || "-" });
    tb.append(el("tr", {},
      el("td", {}, el("span", { class: "kleur", style: `background:${p.kleur}` })),
      el("td", {}, el("b", { text: p.artikelnummer }), p.variant ? ` (${p.variant})` : null),
      el("td", { text: p.omschrijving || "-" }),
      el("td", { class: "getal aantal", text: String(p.aantal) }),
      el("td", {}, ...p.nummers.map((n) => el("span", { class: "nr", text: String(n) }))),
      el("td", {}, dxf)));
  }
  for (const d of r.plaatsingen) {
    dt.append(el("tr", {},
      el("td", {}, el("span", { class: "nr", text: String(d.nr) })),
      el("td", {}, el("span", { class: "kleur", style: `background:${d.kleur}` }), " ", d.artikelnummer),
      el("td", { text: d.methode === "hoeken in mm" ? "hoeken in mm" : "vector + maat" }),
      el("td", { class: "getal", text: `${Math.round(d.overlay * 100)} %` }),
      el("td", { class: "getal", text: `${d.randafstand_px} px` }),
      el("td", { class: "getal", text: `${d.op_foto_pct} %` }),
      el("td", { class: "getal", text: `${d.hoek}°${d.gespiegeld ? " gesp." : ""}` }),
      el("td", { class: "getal", text: d.vectorafstand == null ? "-" : d.vectorafstand.toFixed(3) })));
  }
}

ververs();
