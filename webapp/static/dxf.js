"use strict";
// DXF opladen: berekening stap voor stap en de databasevelden die gevuld worden (naast elkaar).
// Gebruikt $, el en api uit app.js.

let dxfTaak = null, dxfTimer = null;
const BLOKKLEUR = ["#1f5fbf", "#3d8bd9", "#1d8a4e", "#56b07a", "#b7791f", "#d79b3c", "#8e44ad", "#b07cc6", "#c0392b", "#5d6678"];
const BLOKNAAM = {
  B1: "Fourier buitencontour", B2: "wanddikte", B3: "evenwijdige lijnen", B4: "lengteverhoudingen", B5: "hoeken en kromming",
  B6: "kamers", B7: "kamergraaf", B8: "skelet en wandgraaf", B9: "thermische onderbreking", B10: "globale verhoudingen",
};

function toonDxfStatus(s) {
  const info = $("#dxfschrijfinfo");
  const alleen = $("#dxfalleen");
  if (s.offline) {
    info.textContent = "Offline: de app berekent alles, maar slaat niets op. " + (s.server
      ? "SUPABASE_URL of SUPABASE_KEY ontbreekt in de instellingen van de server."
      : (s.env_gevonden ? `In ${s.env_pad} ontbreekt SUPABASE_URL of SUPABASE_KEY.`
                        : `De app vond geen instellingen in ${s.env_pad}.`) + " Vul .env in en start start_web.bat opnieuw.");
    info.hidden = false; alleen.checked = true; alleen.disabled = true;
  } else {
    info.textContent = s.service ? "Opslaan met de service-role key." :
      `Opslaan als ${s.email}: dat mag alleen een beheerder van ${s.klant ? s.klant.naam : "de klant"}.`;
    info.hidden = false; alleen.disabled = false;
  }
  if (s.klant && !$("#dxfleverancier").value) $("#dxfleverancier").placeholder = s.klant.naam.split(" ")[0];
  const lijst = $("#dxfvorige");
  lijst.replaceChildren();
  const taken = s.taken.filter((t) => t.soort === "dxf");
  for (const t of taken) {
    const li = el("li", {}, el("span", { text: t.titel }), el("span", { class: `badge ${t.status}`, text: t.status }));
    li.onclick = () => volgDxf(t.id);
    lijst.append(li);
  }
  $("#dxfvorigevak").hidden = !taken.length;
}

// -- formulier ----------------------------------------------------------------
const dxfZone = $("#dxfzone");
$("#dxfbestand").onchange = async () => {
  const f = $("#dxfbestand").files[0];
  if (!f) return;
  $("#dxftekst").replaceChildren(el("b", { text: f.name }), el("br"), `${(f.size / 1024).toFixed(0)} kB`);
  try {
    const v = await api(`/api/dxf/voorstel?naam=${encodeURIComponent(f.name)}`);
    $("#dxfartikel").placeholder = v.artikelnummer;
    $("#dxfomschrijving").placeholder = "Uit DXF " + f.name.replace(/\.dxf$/i, "").replace(/[_-].*$/, "");
  } catch (_) { /* alleen een voorstel */ }
};
["dragenter", "dragover"].forEach((t) => dxfZone.addEventListener(t, (e) => { e.preventDefault(); dxfZone.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => dxfZone.addEventListener(t, () => dxfZone.classList.remove("over")));
dxfZone.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files.length) { $("#dxfbestand").files = e.dataTransfer.files; $("#dxfbestand").onchange(); }
});
$("#dxfalleen").onchange = () => { $("#dxfknop").textContent = $("#dxfalleen").checked ? "Berekenen" : "Berekenen en opslaan"; };

$("#dxfform").onsubmit = async (e) => {
  e.preventDefault();
  const knop = $("#dxfknop");
  const tekst = knop.textContent;
  knop.disabled = true; knop.textContent = "Opladen…";
  const fd = new FormData(e.target);
  if (!fd.has("vervang")) fd.set("vervang", "0");
  try {
    const d = await api("/api/dxf", { method: "POST", body: fd });
    volgDxf(d.taak);
  } catch (err) {
    $("#dxfleeg").hidden = true; $("#dxfvakken").hidden = false;
    $("#dxffout").textContent = err.message; $("#dxffout").hidden = false;
  } finally { knop.disabled = false; knop.textContent = tekst; }
};

// -- volgen -------------------------------------------------------------------
function volgDxf(id) {
  kiesWeergave("dxf");
  dxfTaak = id;
  clearTimeout(dxfTimer);
  pollDxf();
}

async function pollDxf() {
  const id = dxfTaak;
  let t;
  try { t = await api(`/api/taak/${id}`); } catch (err) { $("#dxffout").textContent = err.message; $("#dxffout").hidden = false; return; }
  if (id !== dxfTaak) return;
  toonDxf(t);
  if (t.status === "bezig" || t.status === "wacht") dxfTimer = setTimeout(pollDxf, 400);
  else ververs();
}

function toonDxf(t) {
  $("#dxfleeg").hidden = true;
  $("#dxfvakken").hidden = false;
  $("#dxftitel").textContent = `· ${t.titel}`;
  const b = $("#dxfstatus");
  b.className = `badge ${t.status}`;
  const opgeslagen = t.resultaat && t.resultaat.opgeslagen;
  b.textContent = `${t.status === "klaar" ? (opgeslagen ? "opgeslagen" : "berekend") : t.status} · ${t.duur} s`;
  $("#dxffout").hidden = !t.fout;
  $("#dxffout").textContent = t.fout || "";

  // stappen: alle meldingen in volgorde, zodat de berekening te volgen is
  const ol = $("#dxfstappen");
  ol.replaceChildren();
  for (const s of t.stappen) {
    const li = el("li", { class: `stap ${s.status}` });
    li.append(el("div", { class: "titel" }, el("span", { text: s.titel }),
      el("span", { class: "duur", text: s.duur != null ? `${s.duur} s` : s.status })));
    if (s.regels.length) li.append(el("ul", { class: "regels" }, ...s.regels.map((r) => el("li", { text: r }))));
    ol.append(li);
  }

  // vector
  $("#dxfvectorvak").hidden = !t.vector;
  if (t.vector) tekenVector(t.vector, t.blokken);

  // doorsnede
  const beeld = t.beelden.find((x) => x.naam === "dxf_voorbeeld.png");
  $("#dxfbeeldvak").hidden = !beeld;
  if (beeld) {
    const src = `/api/taak/${t.id}/beeld/${beeld.naam}`;
    if (!$("#dxfbeeld").src.endsWith(src)) $("#dxfbeeld").src = src;
  }

  // databasevelden
  const vak = $("#dxftabellen");
  const open = new Set([...vak.querySelectorAll("details")].filter((d) => !d.open).map((d) => d.dataset.tabel));
  vak.replaceChildren();
  for (const tb of t.velden) {
    const d = el("details", { class: `dbtabel ${tb.status.replace(/ /g, "-")}` });
    d.dataset.tabel = tb.tabel;
    d.open = !open.has(tb.tabel) && tb.status !== "wacht";
    const kop = el("summary", {}, el("code", { text: tb.titel }),
      el("span", { class: `veldstatus ${tb.status.replace(/ /g, "-")}`, text: tb.status }),
      el("span", { class: "aantal", text: tb.velden.length ? `${tb.velden.length} velden` : "" }));
    d.append(kop);
    if (tb.opmerking) d.append(el("p", { class: "dbopmerking", text: tb.opmerking }));
    if (tb.velden.length) {
      const tabel = el("table", { class: "tabel klein velden" });
      const body = el("tbody");
      for (const v of tb.velden) {
        body.append(el("tr", { class: v.status.replace(/ /g, "-") },
          el("td", { class: "veldnaam" }, el("code", { text: v.naam })),
          el("td", { class: "veldwaarde" }, el("span", { text: v.waarde }), v.uitleg ? el("div", { class: "klein", text: v.uitleg }) : null),
          el("td", {}, el("span", { class: `veldstatus ${v.status.replace(/ /g, "-")}`, text: v.status }))));
      }
      tabel.append(body);
      d.append(tabel);
    }
    vak.append(d);
  }
}

function tekenVector(v, blokken) {
  const W = 700, H = 120, bw = W / v.length, max = Math.max(...v.map(Math.abs), 1e-9);
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H + 18}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "vormvector vorm_v1 per blok");
  let i = 0;
  blokken.forEach((b, k) => {
    const x0 = i * bw;
    const g = document.createElementNS(ns, "g");
    const titel = document.createElementNS(ns, "title");
    titel.textContent = `${b.blok} ${BLOKNAAM[b.blok] || ""} · ${b.dim} waarden · gewicht ${b.gewicht}`;
    g.append(titel);
    for (let j = 0; j < b.dim; j++, i++) {
      const h = Math.max(0.5, (Math.abs(v[i]) / max) * H);
      const r = document.createElementNS(ns, "rect");
      r.setAttribute("x", (i * bw).toFixed(2)); r.setAttribute("y", (H - h).toFixed(2));
      r.setAttribute("width", Math.max(bw - 0.6, 0.6).toFixed(2)); r.setAttribute("height", h.toFixed(2));
      r.setAttribute("fill", BLOKKLEUR[k % BLOKKLEUR.length]);
      g.append(r);
    }
    const tx = document.createElementNS(ns, "text");
    tx.setAttribute("x", ((x0 + i * bw) / 2).toFixed(1)); tx.setAttribute("y", H + 13);
    tx.setAttribute("text-anchor", "middle"); tx.setAttribute("class", "as");
    tx.textContent = b.blok;
    g.append(tx);
    svg.append(g);
  });
  $("#dxfvector").replaceChildren(svg);
}
