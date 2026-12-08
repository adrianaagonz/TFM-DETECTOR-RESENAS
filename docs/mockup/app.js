// Prototipo del frontal: cola de revisión, detalle explicado y decisiones de quien revisa.
(function () {
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => [...document.querySelectorAll(s)];
  const D = window.Detector;
  const COLORS = { alta: "var(--alta)", media: "var(--media)", baja: "var(--baja)" };
  const LECTURA = {
    alta: "Banda alta: revisar primero. En la validación, el 95 % de las reseñas con esta puntuación estaban etiquetadas como engañosas.",
    media: "Banda media: resultado incierto. Solo el 55 % de las reseñas con esta puntuación estaban etiquetadas como engañosas.",
    baja: "Banda baja: prioridad baja. El 8,5 % de las reseñas con esta puntuación estaban etiquetadas como engañosas.",
  };
  const ESTADOS = { pendiente: "Pendiente", sin_indicios: "Sin indicios", plataforma: "A la plataforma", ne: "No evaluable" };
  const MOTIVOS = {
    idioma: "No parece estar en inglés",
    corta: "Menos de 25 palabras",
    vacia: "Texto vacío",
  };

  let state = { negocio: "", ocultar: "", items: [], sel: null, banda: "todas", soloPend: false, q: "" };

  // ---------------------------------------------------------------- carga de datos
  function cargarDemo() {
    state.negocio = window.DEMO.negocio;
    state.ocultar = "Lakeview";
    state.items = window.DEMO.resenas.map((r) => ({ ...r, estado: "pendiente", evaluable: true }));
    state.sel = state.items[0].id;
    render();
  }

  function puntuar(id, texto, negocio) {
    const c = D.comprobar(texto);
    if (!c.ok) return { id, texto, palabras: c.n || 0, evaluable: false, motivo: c.motivo, estado: "ne" };
    return { id, texto, palabras: c.n, evaluable: true, estado: "pendiente", ...D.score(texto, negocio) };
  }

  function analizarPegada() {
    const texto = $("#texto").value, negocio = $("#negocio").value;
    const r = puntuar("manual-" + Date.now().toString(36), texto, negocio);
    const box = $("#pegar-msg");
    if (!r.evaluable) { box.innerHTML = mensajeNoEvaluable(r); return; }
    state.negocio = negocio.trim() || "Reseñas analizadas";
    state.ocultar = negocio;
    state.items = [r];
    state.sel = r.id;
    box.innerHTML = `<div class="msg ok"><b>Reseña analizada.</b>La tienes en la cola y su detalle a la derecha.</div>`;
    render();
  }

  function mensajeNoEvaluable(r) {
    if (r.motivo === "idioma") return `<div class="msg error"><b>Sin puntuación: la reseña no parece estar en inglés.</b>El modelo solo está validado con reseñas de hoteles en inglés. Con otro idioma, la puntuación no significaría nada.</div>`;
    if (r.motivo === "corta") return `<div class="msg error"><b>La reseña es demasiado corta (${r.palabras} palabras).</b>Hacen falta al menos 25 palabras: el corpus con el que se validó el modelo no tiene reseñas más cortas.</div>`;
    return `<div class="msg error"><b>No hay texto que analizar.</b>Pega el texto de la reseña en el cuadro de arriba.</div>`;
  }

  function leerCSV(text) {
    const rows = []; let row = [], cell = "", q = false;
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      if (q) { if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; } else if (ch === '"') q = false; else cell += ch; }
      else if (ch === '"') q = true;
      else if (ch === "," || ch === ";") { row.push(cell); cell = ""; }
      else if (ch === "\n" || ch === "\r") { if (ch === "\r" && text[i + 1] === "\n") i++; row.push(cell); rows.push(row); row = []; cell = ""; }
      else cell += ch;
    }
    if (cell || row.length) { row.push(cell); rows.push(row); }
    return rows.filter((r) => r.some((c) => c.trim()));
  }

  function analizarCSV(nombre, contenido) {
    const box = $("#csv-msg");
    const rows = leerCSV(contenido);
    if (!rows.length) { box.innerHTML = `<div class="msg error"><b>El archivo está vacío.</b>Comprueba que es un CSV con una fila por reseña.</div>`; return; }
    const head = rows[0].map((h) => h.trim().toLowerCase());
    const col = head.findIndex((h) => ["texto", "text", "review", "reseña", "resena"].includes(h));
    if (col < 0) {
      box.innerHTML = `<div class="msg error"><b>No se encuentra la columna con el texto de las reseñas.</b>Columnas del archivo: ${head.map((h) => `<code>${esc(h || "(vacía)")}</code>`).join(", ")}. Renombra la del texto como <code>texto</code> y vuelve a subirlo.</div>`;
      return;
    }
    if (rows.length - 1 > 5000) { box.innerHTML = `<div class="msg error"><b>El archivo tiene ${rows.length - 1} filas.</b>El máximo son 5.000 reseñas por análisis. Divide el archivo en partes.</div>`; return; }
    const idCol = head.findIndex((h) => ["id", "review_id"].includes(h));
    const negocio = $("#negocio-csv").value;
    state.items = rows.slice(1).map((r, i) => puntuar(idCol >= 0 && r[idCol] ? r[idCol] : `fila-${i + 2}`, r[col] || "", negocio));
    state.negocio = negocio.trim() || nombre;
    state.ocultar = negocio;
    const ne = state.items.filter((x) => !x.evaluable).length;
    state.sel = (state.items.filter((x) => x.evaluable).sort((a, b) => b.puntuacion - a.puntuacion)[0] || state.items[0]).id;
    box.innerHTML = `<div class="msg ${ne ? "warn" : "ok"}"><b>${state.items.length - ne} ${state.items.length - ne === 1 ? "reseña analizada" : "reseñas analizadas"}.</b>${ne ? `${ne === 1 ? "1 no se ha podido evaluar" : ne + " no se han podido evaluar"} (idioma o longitud): ${ne === 1 ? "aparece" : "aparecen"} al final de la cola como «No evaluable».` : "Todas se han podido evaluar."}</div>`;
    render();
  }

  // ---------------------------------------------------------------- pintado
  function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
  function etiqueta(t) { return t.replace(/hotelname/g, "«nombre del hotel»"); }

  function visibles() {
    const q = state.q.toLowerCase();
    return state.items
      .filter((x) => state.banda === "todas" || x.banda === state.banda)
      .filter((x) => !state.soloPend || x.estado === "pendiente")
      .filter((x) => !q || x.texto.toLowerCase().includes(q))
      .sort((a, b) => (b.evaluable - a.evaluable) || ((b.puntuacion || 0) - (a.puntuacion || 0)));
  }

  function render() {
    const ev = state.items.filter((x) => x.evaluable);
    const n = { alta: 0, media: 0, baja: 0 };
    ev.forEach((x) => n[x.banda]++);
    $("#negocio-actual").textContent = state.negocio;
    $("#n-total").textContent = ev.length;
    ["alta", "media", "baja"].forEach((b) => ($("#c-" + b).textContent = n[b]));
    $("#n-alta").textContent = n.alta;
    $("#n-revisadas").textContent = ev.filter((x) => x.banda === "alta" && x.estado !== "pendiente").length;
    $("#dist-bar").innerHTML = ["alta", "media", "baja"].filter((b) => n[b]).map((b) => `<div style="width:${(100 * n[b]) / ev.length}%;background:${COLORS[b]}" title="${b}: ${n[b]}"></div>`).join("");
    $("#dist-legend").innerHTML = ["alta", "media", "baja"].map((b) => `<span><i class="dot" style="background:${COLORS[b]}"></i>${b[0].toUpperCase() + b.slice(1)} ${ev.length ? Math.round((100 * n[b]) / ev.length) : 0} %</span>`).join("");

    const rows = visibles();
    $("#tbody").innerHTML = rows.map((x) => `
      <tr data-id="${esc(x.id)}" class="${x.id === state.sel ? "sel" : ""}">
        <td>${x.evaluable ? `<div class="sc"><b>${x.puntuacion}</b><div class="mbar"><i style="width:${x.puntuacion}%;background:${COLORS[x.banda]}"></i></div><span class="chip ${x.banda}">${x.banda[0].toUpperCase() + x.banda.slice(1)}</span></div>` : `<span class="chip ne">No evaluable</span>`}</td>
        <td><span class="extract">${esc(x.texto)}</span></td>
        <td class="n">${x.palabras}</td>
        <td><span class="est ${x.estado === "sin_indicios" ? "rev" : x.estado === "plataforma" ? "plat" : ""}">${ESTADOS[x.estado]}</span></td>
      </tr>`).join("") || `<tr><td colspan="4" class="muted">No hay reseñas con estos filtros.</td></tr>`;
    $("#cola-info").textContent = `Mostrando ${rows.length} de ${state.items.length} · ordenadas de mayor a menor semejanza`;
    $$("#tbody tr[data-id]").forEach((tr) => tr.addEventListener("click", () => { state.sel = tr.dataset.id; render(); }));
    renderDetalle();
    const selRow = $("#tbody tr.sel");
    if (selRow) selRow.scrollIntoView({ block: "nearest" });
  }

  function resaltar(texto, senales) {
    const toks = D.tokens(texto, state.ocultar);
    const peso = new Map();
    senales.suben_la_puntuacion.forEach((s) => peso.set(s.termino, "up"));
    senales.bajan_la_puntuacion.forEach((s) => peso.set(s.termino, "down"));
    const marca = new Array(toks.length).fill(null);
    toks.forEach((t, i) => {
      if (peso.has(t.t)) marca[i] = marca[i] || peso.get(t.t);
      if (i > 0) { const k = toks[i - 1].t + " " + t.t; if (peso.has(k)) { marca[i - 1] = marca[i - 1] || peso.get(k); marca[i] = marca[i] || peso.get(k); } }
    });
    let out = "", pos = 0;
    toks.forEach((t, i) => {
      if (!marca[i]) return;
      out += esc(texto.slice(pos, t.a)) + `<mark class="${marca[i]}">${esc(texto.slice(t.a, t.b))}</mark>`;
      pos = t.b;
    });
    return out + esc(texto.slice(pos));
  }

  function lista(items, cls) {
    const max = Math.max(...items.map((s) => Math.abs(s.contribucion)), 0.001);
    return items.map((s) => `<div class="term ${cls}"><span>${esc(etiqueta(s.termino))}</span><div class="tb" style="width:${Math.max(8, (100 * Math.abs(s.contribucion)) / max)}%"></div></div>`).join("") || `<div class="muted small">Ninguna</div>`;
  }

  function renderDetalle() {
    const x = state.items.find((i) => i.id === state.sel);
    const body = $("#detalle-body");
    if (!x) { body.innerHTML = `<p class="muted">Selecciona una reseña de la cola.</p>`; return; }
    if (!x.evaluable) {
      body.innerHTML = `<div class="det-meta"><span>Reseña ${esc(x.id)} · ${x.palabras} palabras</span><span class="chip ne">No evaluable</span></div>
        ${mensajeNoEvaluable(x)}<div class="texto" style="margin-top:12px">${esc(x.texto)}</div>`;
      return;
    }
    const avisos = [];
    if (x.banda === "media") avisos.push(`<div class="msg warn"><b>Resultado incierto.</b>Esta puntuación no inclina la balanza: en la validación, las reseñas de esta banda eran engañosas algo más de la mitad de las veces. Léela antes de decidir y no la trates como indicio.</div>`);
    if (x.palabras <= 102) avisos.push(`<div class="msg info"><b>Reseña corta (${x.palabras} palabras).</b>Con poco texto el modelo acierta menos: un 85,6 % en las reseñas cortas, frente a un 89–90 % en las más largas.</div>`);
    body.innerHTML = `
      <div class="det-meta"><span>Reseña ${esc(x.id)} · ${x.palabras} palabras</span><span class="est ${x.estado === "sin_indicios" ? "rev" : x.estado === "plataforma" ? "plat" : ""}">${ESTADOS[x.estado]}</span></div>
      <div class="det-score">
        <div class="num">${x.puntuacion}<small> / 100</small><div class="small muted" style="font-weight:400;margin-top:4px">de semejanza</div></div>
        <div>
          <div class="gwrap"><div class="gauge"><div></div><div></div><div></div></div><div class="marker" style="left:${x.puntuacion}%"></div></div>
          <div class="gticks"><span style="left:0">0</span><span style="left:40%">40</span><span style="left:70%">70</span><span style="left:100%">100</span></div>
          <p class="lectura">${LECTURA[x.banda]}</p>
        </div>
      </div>
      ${avisos.join("")}
      <div class="texto" style="margin-top:10px">${resaltar(x.texto, x.senales)}</div>
      <div class="leyenda"><span><mark class="up">palabra</mark> sube la puntuación</span><span><mark class="down">palabra</mark> la baja</span></div>
      <div class="porque">
        <div><h4>Lo que más la sube</h4>${lista(x.senales.suben_la_puntuacion, "up")}</div>
        <div><h4>Lo que más la baja</h4>${lista(x.senales.bajan_la_puntuacion, "down")}</div>
      </div>
      <div class="aviso">${esc(D.aviso)}</div>
      <div class="acciones">
        <button class="btn" data-accion="sin_indicios">Revisada: sin indicios</button>
        <button class="btn primary" data-accion="plataforma">Pedir revisión a la plataforma</button>
        ${x.estado !== "pendiente" ? `<button class="btn" data-accion="pendiente">Deshacer</button>` : ""}
        <button class="btn" data-accion="siguiente">Siguiente pendiente →</button>
      </div>`;
    $$("[data-accion]").forEach((b) => b.addEventListener("click", () => accion(b.dataset.accion)));
  }

  function accion(a) {
    const x = state.items.find((i) => i.id === state.sel);
    if (a !== "siguiente") x.estado = a;
    if (a !== "pendiente") {
      const sig = visibles().find((i) => i.evaluable && i.estado === "pendiente" && i.id !== x.id);
      if (sig) state.sel = sig.id;
    }
    render();
  }

  function exportar() {
    const head = ["id", "puntuacion_semejanza", "banda", "estado", "palabras", "senales_que_suben", "texto"];
    const lines = [head.join(",")].concat(visibles().map((x) => [x.id, x.evaluable ? x.puntuacion : "", x.evaluable ? x.banda : "no evaluable", ESTADOS[x.estado], x.palabras,
      x.evaluable ? x.senales.suben_la_puntuacion.map((s) => etiqueta(s.termino)).join(" | ") : MOTIVOS[x.motivo], x.texto]
      .map((v) => `"${String(v).replace(/"/g, '""')}"`).join(",")));
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob(["﻿" + lines.join("\n")], { type: "text/csv" }));
    a.download = "cola_revision.csv";
    a.click();
  }

  // ---------------------------------------------------------------- eventos
  function tab(name) {
    $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
    $$(".tabpane").forEach((p) => (p.hidden = p.dataset.pane !== name));
  }
  $$(".tab").forEach((t) => t.addEventListener("click", () => tab(t.dataset.tab)));
  $("#btn-demo").addEventListener("click", cargarDemo);
  $("#btn-analizar").addEventListener("click", analizarPegada);
  $("#btn-export").addEventListener("click", exportar);
  $("#btn-ayuda").addEventListener("click", () => $("#ayuda").showModal());
  $("#file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) f.text().then((t) => analizarCSV(f.name, t)); });
  const drop = $("#drop");
  drop.addEventListener("dragover", (e) => e.preventDefault());
  drop.addEventListener("drop", (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) f.text().then((t) => analizarCSV(f.name, t)); });
  $$(".seg button").forEach((b) => b.addEventListener("click", () => { state.banda = b.dataset.banda; $$(".seg button").forEach((x) => x.classList.toggle("on", x === b)); render(); }));
  $$(".banda-tile").forEach((b) => b.addEventListener("click", () => $(`.seg button[data-banda="${b.dataset.filtro}"]`).click()));
  $("#solo-pend").addEventListener("change", (e) => { state.soloPend = e.target.checked; render(); });
  $("#buscar").addEventListener("input", (e) => { state.q = e.target.value; render(); });

  // Escenas para las capturas del documento (index.html#escena=...)
  const ESCENAS = {
    incierta: () => { cargarDemo(); $('.seg button[data-banda="media"]').click(); state.sel = state.items.find((x) => x.banda === "media" && x.palabras > 102).id; render(); },
    corta: () => { cargarDemo(); state.sel = state.items.find((x) => x.banda === "alta" && x.palabras <= 70).id; render(); },
    revisando: () => {
      cargarDemo();
      state.items.slice(0, 5).forEach((x, i) => (x.estado = i === 1 ? "sin_indicios" : "plataforma"));
      state.soloPend = false; state.sel = state.items[5].id; render();
    },
    idioma: () => {
      cargarDemo(); tab("pegar"); $("#negocio").value = "Hotel Lakeview";
      $("#texto").value = "Nos alojamos tres noches en el Hotel Lakeview. La habitación era amplia y muy limpia, el personal fue amabilísimo y el desayuno, espectacular. ¡Repetiremos sin duda!";
      analizarPegada();
    },
    muycorta: () => {
      cargarDemo(); tab("pegar"); $("#negocio").value = "Hotel Lakeview";
      $("#texto").value = "Amazing hotel!!! Best stay ever, totally recommend it to everyone.";
      analizarPegada();
    },
    csv: () => { cargarDemo(); tab("csv"); $("#negocio-csv").value = "Hotel Lakeview"; analizarCSV("resenas_octubre.csv", "fecha;autor;comentario;estrellas\n2026-10-02;anon;Great stay;5\n"); },
  };
  const escena = new URLSearchParams(location.hash.slice(1)).get("escena");
  (ESCENAS[escena] || cargarDemo)();
})();
