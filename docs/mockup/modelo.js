// Puntuación en el navegador con el modelo final de la entrega 3 (TF-IDF + regresión logística).
// Reproduce src/predict.py: sustituye el nombre del negocio por "hotelname", calcula el TF-IDF
// (sublinear, norma L2) con el vocabulario exportado por src/export_web.py y aplica la regresión.
(function () {
  const M = window.MODELO;
  const WORD = /[\p{L}\p{N}\p{M}_]+/gu;          // equivalente al token_pattern de scikit-learn
  const HOTEL_RE = new RegExp(M.nombres_hotel.replace("(?i)", ""), "giu");

  // Fragmentos que se sustituyen por "hotelname": el nombre del negocio y los hoteles del corpus.
  function maskSpans(text, negocio) {
    const spans = [];
    const name = (negocio || "").trim();
    if (name) {
      const re = new RegExp(name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "giu");
      for (const m of text.matchAll(re)) spans.push([m.index, m.index + m[0].length]);
    }
    for (const m of text.matchAll(HOTEL_RE)) spans.push([m.index, m.index + m[0].length]);
    spans.sort((a, b) => a[0] - b[0]);
    const out = [];
    for (const s of spans) if (!out.length || s[0] >= out[out.length - 1][1]) out.push(s);
    return out;
  }

  // Tokens con su posición en el texto original, para puntuar y para resaltar.
  function tokens(text, negocio) {
    const spans = maskSpans(text, negocio);
    const toks = [];
    let pos = 0;
    const words = (from, to) => {
      for (const m of text.slice(from, to).matchAll(WORD)) {
        if ([...m[0]].length >= 2) toks.push({ t: m[0].toLowerCase(), a: from + m.index, b: from + m.index + m[0].length });
      }
    };
    for (const [a, b] of spans) { words(pos, a); toks.push({ t: "hotelname", a, b }); pos = b; }
    words(pos, text.length);
    return toks;
  }

  function score(text, negocio) {
    const toks = tokens(text, negocio);
    const tf = new Map();
    const add = (term) => { if (M.vocabulario[term]) tf.set(term, (tf.get(term) || 0) + 1); };
    toks.forEach((x, i) => { add(x.t); if (i > 0) add(toks[i - 1].t + " " + x.t); });
    let norm = 0;
    const w = new Map();
    for (const [term, n] of tf) { const v = (1 + Math.log(n)) * M.vocabulario[term][0]; w.set(term, v); norm += v * v; }
    norm = Math.sqrt(norm) || 1;
    let z = M.intercepto;
    const contrib = [];
    for (const [term, v] of w) { const c = (v / norm) * M.vocabulario[term][1]; z += c; contrib.push({ termino: term, contribucion: c }); }
    const p = 1 / (1 + Math.exp(-z));
    const s = Math.round(100 * p);
    contrib.sort((x, y) => y.contribucion - x.contribucion);
    return {
      puntuacion: s,
      banda: banda(s),
      senales: {
        suben_la_puntuacion: contrib.filter((c) => c.contribucion > 0).slice(0, 4),
        bajan_la_puntuacion: contrib.filter((c) => c.contribucion < 0).reverse().slice(0, 4),
      },
    };
  }

  function banda(s) { return M.bandas.find(([lo, hi]) => lo <= s && s < hi)[2]; }

  // Comprobaciones previas: el modelo solo está validado con reseñas de hoteles en inglés de 25 palabras o más.
  const EN = new Set("the and was to a of in i we it is for my with at our that this were had on they but not very room hotel staff you be as there from have so stay would all".split(" "));
  function comprobar(text) {
    const palabras = (text.match(WORD) || []).filter((x) => [...x].length >= 1);
    const n = palabras.length;
    if (!text.trim()) return { ok: false, motivo: "vacia" };
    const enRatio = palabras.filter((x) => EN.has(x.toLowerCase())).length / Math.max(n, 1);
    if (n >= 8 && enRatio < 0.12) return { ok: false, motivo: "idioma", n };
    if (n < 25) return { ok: false, motivo: "corta", n };
    return { ok: true, n, corta: n <= 102 };
  }

  window.Detector = { tokens, score, banda, comprobar, aviso: M.aviso };
})();
