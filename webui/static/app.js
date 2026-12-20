"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const markE = (s) => esc(s).replace(/([^\s,.!?;:]*[éÉ][^\s,.!?;:]*)/g, "<mark>$1</mark>");
const fmtSec = (s) => (s == null ? "-" : s >= 60 ? `${Math.floor(s / 60)}m ${Math.round(s % 60)}d` : `${Math.round(s)}d`);

const S = { init: null, lex: null, lexKind: "word", lexRows: [], pollTimer: null, session: null, sessionTimer: null, lastJobStatus: null, lastColabPollAt: 0, previewTimer: null };
const DRAFT_KEY = "bengvoice.draft.v1";

function renderNormTokens(chunk) {
  const toks = chunk.norm_tokens;
  if (!toks || !toks.length) return markE(chunk.tts_text);
  return toks.map((t) => {
    const inner = t.has_etaling ? markE(t.text) : esc(t.text);
    if (t.changed) {
      const tip = t.orig ? `Diubah normalizer dari: ${t.orig}` : "Ditambahkan normalizer";
      return `<span class="norm-changed" title="${esc(tip)}">${inner}</span>`;
    }
    return inner;
  }).join(" ");
}

const MAIN_SLIDERS = [
  ["exaggeration", "Ekspresi (exaggeration)", 0.01],
  ["cfg_weight", "Kepatuhan ref (cfg)", 0.01],
  ["temperature", "Variasi (temperature)", 0.01],
  ["speed", "Tempo (speed)", 0.01],
  ["pitch_semitone", "Nada (semitone)", 0.05],
];
const PAUSE_SLIDERS = [
  ["pause_clause_sec", "Koma / klausa"],
  ["pause_colon_sec", "Titik dua"],
  ["pause_sentence_sec", "Titik"],
  ["pause_exclamation_sec", "Seru (!)"],
  ["pause_question_sec", "Tanya (?)"],
  ["pause_paragraph_sec", "Antar-paragraf"],
];

const TOKEN_KEY = "bengvoice.token";
async function api(path, body, _retried = false) {
  const headers = {};
  const tok = sessionStorage.getItem(TOKEN_KEY);
  if (tok) headers["X-Auth-Token"] = tok;
  const opt = body === undefined ? { headers } : { method: "POST", headers: { ...headers, "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const data = await r.json().catch(() => ({}));
  if (r.status === 401 && data.auth_required && !_retried) {
    const entered = prompt("Masukkan token akses beng-voice (tercetak di konsol server):");
    if (entered && entered.trim()) {
      sessionStorage.setItem(TOKEN_KEY, entered.trim());
      return api(path, body, true);
    }
  }
  if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
}

function toast(msg, bad = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast" + (bad ? " bad" : "");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.add("hidden"), bad ? 7000 : 3500);
}

// ------------------------------------------------------------------ sliders
function sliderEl(key, label, min, max, step) {
  const d = document.createElement("div");
  d.className = "slider";
  d.dataset.key = key;
  d.innerHTML = `<span class="name">${esc(label)}</span>
    <input type="range" min="${min}" max="${max}" step="${step}">
    <input type="number" min="${min}" max="${max}" step="${step}">`;
  const [rng, num] = $$("input", d);
  rng.addEventListener("input", () => { num.value = rng.value; markChanged(); saveDraft(); });
  num.addEventListener("input", () => { rng.value = num.value; markChanged(); saveDraft(); });
  return d;
}
function setSlider(key, v) {
  const d = $(`.slider[data-key="${key}"]`);
  if (!d) return;
  const [rng, num] = $$("input", d);
  rng.value = v; num.value = v;
}
function getSlider(key) {
  const d = $(`.slider[data-key="${key}"]`);
  return d ? parseFloat($$("input", d)[1].value) : null;
}
function buildSliders() {
  const L = S.init.param_limits;
  const box = $("#sliders"); box.innerHTML = "";
  MAIN_SLIDERS.forEach(([k, lbl, st]) => box.appendChild(sliderEl(k, lbl, L[k][0], L[k][1], st)));
  const pb = $("#pauseSliders"); pb.innerHTML = "";
  PAUSE_SLIDERS.forEach(([k, lbl]) => pb.appendChild(sliderEl(k, lbl, L[k][0], L[k][1], 0.01)));
  const bb = $("#boostSliders"); bb.innerHTML = "";
  const [blo, bhi] = S.init.boost_limits;
  bb.appendChild(sliderEl("q_boost", "Boost kalimat tanya", blo, bhi, 0.01));
  bb.appendChild(sliderEl("e_boost", "Boost kalimat seru", blo, bhi, 0.01));
}
function presetBase() {
  return S.init.presets[$("#preset").value] || {};
}
function applyPreset(name, keepOverrides = null) {
  const p = S.init.presets[name];
  if (!p) return;
  [...MAIN_SLIDERS, ...PAUSE_SLIDERS].forEach(([k]) => setSlider(k, keepOverrides?.[k] ?? p[k] ?? 0));
  const r = S.init.punctuation_rules;
  setSlider("q_boost", keepOverrides?.q_boost ?? r.exaggeration_boost_question ?? 0.14);
  setSlider("e_boost", keepOverrides?.e_boost ?? r.exaggeration_boost_exclamation ?? 0.16);
  $("#ref").value = keepOverrides?.ref ?? p.ref;
  markChanged();
}
function markChanged() {
  const p = presetBase();
  const r = S.init.punctuation_rules;
  $$(".slider").forEach((d) => {
    const k = d.dataset.key;
    const base = k === "q_boost" ? r.exaggeration_boost_question : k === "e_boost" ? r.exaggeration_boost_exclamation : p[k];
    d.classList.toggle("changed", base !== undefined && Math.abs(getSlider(k) - base) > 1e-6);
  });
}

// ------------------------------------------------------------------ params & draft
function params() {
  const ov = { ref: $("#ref").value };
  [...MAIN_SLIDERS, ...PAUSE_SLIDERS].forEach(([k]) => (ov[k] = getSlider(k)));
  return {
    text: $("#script").value,
    basename: $("#basename").value,
    preset: $("#preset").value,
    model: $("#model").value,
    mastering: $("#mastering").value,
    overrides: ov,
    q_boost: getSlider("q_boost"),
    e_boost: getSlider("e_boost"),
    max_render_min: parseFloat($("#maxMin").value) || 45,
    keep_warm: $("#keepWarm") ? $("#keepWarm").checked : true,
    idle_timeout_min: parseInt($("#idleMin")?.value || "15", 10) || 15,
  };
}
function saveDraft() {
  try {
    const p = params();
    localStorage.setItem(DRAFT_KEY, JSON.stringify({ ...p, ...p.overrides }));
  } catch (_) { /* abaikan */ }
}
function loadDraft() {
  try { return JSON.parse(localStorage.getItem(DRAFT_KEY) || "null"); } catch (_) { return null; }
}

function buildSimpleButtons() {
  const box = $("#simplePresetGrid");
  if (!box) return;
  const list = S.init.simple_presets || [];
  box.innerHTML = list.map((sp) => `<button type="button" class="preset-btn" data-simple-preset="${esc(sp.key)}">
    <b>${esc(sp.label)}</b><span>${esc(sp.desc || "")}</span></button>`).join("");
  $$("[data-simple-preset]", box).forEach((btn) => {
    btn.onclick = () => {
      const key = btn.dataset.simplePreset;
      $("#preset").value = key;
      applyPreset(key);
      syncSimpleButtons();
      saveDraft();
      scheduleAutoPreview();
    };
  });
}
function syncSimpleButtons() {
  const cur = $("#preset").value;
  const p = S.init.presets[cur] || {};
  $$("[data-simple-preset]").forEach((btn) => btn.classList.toggle("active", btn.dataset.simplePreset === cur));
  const meta = $("#activePresetMeta");
  if (meta) meta.textContent = `${p.label || cur} · Speed ${Number(p.speed ?? 1).toFixed(2)} · Pitch ${Number(p.pitch_semitone ?? 0).toFixed(2)}`;
}
function scheduleAutoPreview() {
  clearTimeout(S.previewTimer);
  if (!$("#script").value.trim()) {
    $("#previewBox")?.classList.add("hidden");
    const cb = $("#cacheBadge"); if (cb) cb.textContent = "";
    return;
  }
  S.previewTimer = setTimeout(() => { doPreview(true); }, 450);
}

// ------------------------------------------------------------------ init
async function init() {
  S.init = await api("/api/init");
  const ps = $("#preset");
  const simpleKeys = new Set((S.init.simple_presets || []).map((x) => x.key));
  const simpleOpts = (S.init.simple_presets || []).map((sp) => `<option value="${esc(sp.key)}">${esc(sp.label)} (Sederhana)</option>`).join("");
  const advOpts = Object.entries(S.init.presets).filter(([k]) => !simpleKeys.has(k)).map(([k, v]) => `<option value="${esc(k)}">${esc(v.label || k)}${v._webui ? " ★" : ""}</option>`).join("");
  ps.innerHTML = `<optgroup label="Mode Sederhana (4 Preset)">${simpleOpts}</optgroup><optgroup label="Preset Lanjutan">${advOpts}</optgroup>`;
  $("#model").innerHTML = Object.keys(S.init.models).map((k) => {
    const label = k === "v4" ? "beng_t3_v4 (baru - uji telinga)" : (k === "v3_1" ? "beng_t3_v3_1 (aktif)" : "beng_t3_" + k);
    return `<option value="${k}">${label}</option>`;
  }).join("");
  $("#ref").innerHTML = S.init.refs.map((r) => `<option value="${esc(r)}">${esc(r.replace("bank/", ""))}</option>`).join("");
  $("#mastering").innerHTML = Object.entries(S.init.mastering_profiles).map(([k, v]) => `<option value="${k}">${esc(v.label)}</option>`).join("") + `<option value="none">Tanpa mastering (WAV asli saja)</option>`;
  buildSliders();
  buildSimpleButtons();

  const d = loadDraft();
  ps.value = d?.preset && S.init.presets[d.preset] ? d.preset : (S.init.default_simple_preset || S.init.default_preset);
  $("#model").value = d?.model && S.init.models[d.model] ? d.model : S.init.default_model;
  $("#mastering").value = d?.mastering || S.init.default_master;
  if (d) {
    $("#script").value = d.text || "";
    $("#basename").value = d.basename || "narasi";
    $("#maxMin").value = d.max_render_min || 45;
    if ($("#keepWarm") && d.keep_warm !== undefined) $("#keepWarm").checked = Boolean(d.keep_warm);
    if ($("#idleMin") && d.idle_timeout_min != null) $("#idleMin").value = String(d.idle_timeout_min);
  }
  applyPreset(ps.value, d && d.preset === ps.value ? d : null);
  syncSimpleButtons();
  updateCharCount();

  ps.addEventListener("change", () => { applyPreset(ps.value); syncSimpleButtons(); saveDraft(); scheduleAutoPreview(); });
  ["#model", "#ref", "#mastering", "#basename", "#maxMin"].forEach((s) => $(s).addEventListener("change", () => { markChanged(); saveDraft(); scheduleAutoPreview(); }));
  if ($("#keepWarm")) $("#keepWarm").addEventListener("change", saveDraft);
  if ($("#idleMin")) $("#idleMin").addEventListener("change", saveDraft);
  if ($("#btnStopSession")) $("#btnStopSession").onclick = stopWarmSession;
  $("#script").addEventListener("input", () => { updateCharCount(); saveDraft(); scheduleAutoPreview(); });
  $("#btnResetPreset").onclick = () => { applyPreset(ps.value); syncSimpleButtons(); saveDraft(); toast("Nilai dikembalikan ke preset"); };
  $("#btnSavePreset").onclick = savePreset;
  $("#btnPreview").onclick = () => doPreview(false);
  $("#btnRender").onclick = () => startRender(false, false);
  if ($("#btnRenderFull")) $("#btnRenderFull").onclick = () => startRender(false, true);
  $("#btnDry").onclick = () => startRender(true, false);
  $("#btnCancel").onclick = cancelJob;
  $("#oauthContinue").onclick = oauthContinue;
  $("#oauthCopy").onclick = () => copyText($("#oauthUrl").value);
  $("#btnColabRefresh").onclick = refreshColab;
  $("#btnColabStop").onclick = emergencyStop;
  $("#btnHistRefresh").onclick = loadHistory;
  $$(".toolbar [data-insert]").forEach((b) => (b.onclick = () => insertAtCursor(b.dataset.insert)));
  $$(".toolbar [data-wrap]").forEach((b) => (b.onclick = () => wrapSelection(b.dataset.wrap)));
  $$(".tab").forEach((t) => (t.onclick = () => switchTab(t.dataset.tab)));
  $$(".segbtn").forEach((b) => (b.onclick = () => switchLex(b.dataset.kind)));
  $("#lexFilter").addEventListener("input", renderLexRows);
  $("#lexAdd").onclick = () => { S.lexRows.unshift({ k: "", v: "", dirty: true }); $("#lexFilter").value = ""; renderLexRows(); $("#lexBody input")?.focus(); };
  $("#lexSave").onclick = saveLex;
  $("#lexTestBtn").onclick = lexTest;
  $("#lexTest").addEventListener("keydown", (e) => { if (e.key === "Enter") lexTest(); });

  refreshColab();
  pollSession();
  pollJob(true);
}

function updateCharCount() {
  const n = $("#script").value.length;
  $("#charCount").textContent = `${n} / ${S.init.max_text_chars} karakter`;
}
function insertAtCursor(txt) {
  const ta = $("#script");
  const [a, b] = [ta.selectionStart, ta.selectionEnd];
  ta.setRangeText(txt, a, b, "end");
  ta.focus(); updateCharCount(); saveDraft();
}
function wrapSelection(tag) {
  const ta = $("#script");
  const [a, b] = [ta.selectionStart, ta.selectionEnd];
  const sel = ta.value.slice(a, b) || "teks";
  ta.setRangeText(`[${tag}]${sel}[/${tag}]`, a, b, "end");
  ta.focus(); updateCharCount(); saveDraft();
}
async function copyText(t) {
  try { await navigator.clipboard.writeText(t); toast("Disalin"); }
  catch (_) { const ta = $("#oauthUrl"); ta.select(); document.execCommand("copy"); toast("Disalin"); }
}
function switchTab(name) {
  $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  $$(".tabpane").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  if (name === "kamus" && !S.lex) loadLex();
  if (name === "riwayat") loadHistory();
}

// ------------------------------------------------------------------ preview & pra-audit
async function doPreview(silent = false) {
  const box = $("#previewBox");
  try {
    const r = await api("/api/preview", params());
    const a = r.audit || { status: "green", blockers: [], warnings: [], unknown_terms: [], table_suggestions: [], ambiguous_conventions: [] };
    const cs = r.cache_summary || { total: r.chunks.length, cached: 0, changed: r.chunks.length };
    const cb = $("#cacheBadge");
    if (cb) cb.textContent = cs.cached > 0 ? `Cache: ${cs.cached}/${cs.total} tetap · ${cs.changed} berubah` : `${cs.total} chunk siap render`;
    const statusLabel = a.status === "red"
      ? "🔴 Ada masalah kritis — perbaiki dulu sebelum bakar CCU"
      : a.status === "yellow"
        ? "🟡 Siap dengan catatan — cek kamus / ritme di bawah"
        : "🟢 Naskah bersih & siap render (0 digit mentah)";

    let auditHtml = `<div class="audit-box ${esc(a.status)}">
      <div class="audit-head"><b>${statusLabel}</b>
        <span class="muted small">Estimasi CCU: ~${a.estimated_ccu_render ?? "-"} (render) · ~${a.estimated_ccu_with_startup ?? "-"} (termasuk startup VM)</span>
      </div>`;

    if (a.blockers?.length) {
      auditHtml += `<ul class="audit-list red">${a.blockers.map((b) => `<li>${esc(b.message)}</li>`).join("")}</ul>`;
    }
    if (a.table_suggestions?.length) {
      auditHtml += `<div class="table-sug"><b>Pratinjau konversi tabel (templat objektif per baris):</b>\n${esc(a.table_suggestions.map((t) => t.suggested_narration).join("\n\n"))}</div>
        <button class="btn small primary" id="btnApproveTable">Terapkan konversi tabel (persetujuan saya)</button>`;
    }
    if (a.warnings?.length) {
      auditHtml += `<ul class="audit-list yellow">${a.warnings.map((w) => `<li>${esc(w.message)}</li>`).join("")}</ul>`;
    }
    if (a.unknown_terms?.length) {
      auditHtml += `<div class="small muted" style="margin-top:6px">Tambahkan cepat istilah asing/singkatan ke Kamus:</div>` +
        a.unknown_terms.slice(0, 10).map((term) => `<div class="unk-row">
          <span class="tag">${esc(term)}</span> →
          <input data-unk-term="${esc(term)}" placeholder="ejaan dibaca…">
          <button class="btn small" data-unk-save="${esc(term)}">+ Simpan ke Kamus</button>
        </div>`).join("");
    }
    if (a.ambiguous_conventions?.length) {
      auditHtml += `<details><summary>Catatan konvensi pelafalan ambigu (${a.ambiguous_conventions.length})</summary><ul class="audit-list">${a.ambiguous_conventions.map((c) => `<li><b>${esc(c.label)}:</b> default <i>${esc(c.default_behavior)}</i> (${esc(c.alternative)})</li>`).join("")}</ul></details>`;
    }
    auditHtml += `</div>`;

    const rows = r.chunks.map((c) => {
      const chBadge = c.cached ? `<span class="tag ok-tag">cache</span>` : (cs.cached > 0 ? `<span class="tag changed-badge">berubah</span>` : "");
      return `<tr class="${(!c.cached && cs.cached > 0) ? "row-changed" : ""}">
      <td class="muted">${c.section}.${c.chunk} ${chBadge}</td>
      <td>${renderNormTokens(c)}${c.style_override ? ` <span class="tag">${esc(c.style_override)}</span>` : ""}</td>
      <td><span class="tag">${esc(c.punct_type)}</span></td>
      <td>${c.pause_after_sec.toFixed(2)}s</td></tr>`;
    }).join("");
    box.innerHTML = `${auditHtml}<div class="kv">
        <div>Bagian<b>${r.sections}</b></div><div>Chunk<b>${r.chunks.length}</b></div>
        <div>Kata<b>${r.total_words}</b></div><div>Total jeda<b>${r.total_pause_sec}s</b></div>
        <div>Perkiraan durasi<b>~${fmtSec(r.estimated_duration_sec)}</b></div></div>
      <p class="muted small"><b>Teks yang akan dibacakan:</b> kata <span class="norm-changed">bergaris bawah</span> diubah oleh normalizer (arahkan kursor untuk melihat teks asli), <mark>é</mark> = e-taling.</p>
      <table><thead><tr><th>#</th><th>Teks yang akan dibacakan</th><th>Tipe</th><th>Jeda</th></tr></thead><tbody>${rows}</tbody></table>`;
    box.classList.remove("hidden");

    const btnTbl = $("#btnApproveTable", box);
    if (btnTbl) {
      btnTbl.onclick = async () => {
        try {
          const conv = await api("/api/table-convert", { text: $("#script").value });
          $("#script").value = conv.converted_text;
          updateCharCount(); saveDraft();
          toast(`${conv.tables_count} tabel dikonversi sesuai persetujuan`);
          doPreview();
        } catch (e) { toast(e.message, true); }
      };
    }
    $$("[data-unk-save]", box).forEach((btn) => {
      btn.onclick = async () => {
        const term = btn.dataset.unkSave;
        const inp = $(`input[data-unk-term="${CSS.escape(term)}"]`, box);
        const val = (inp?.value || "").trim();
        if (!val) return toast(`Isi ejaan untuk '${term}' dulu`, true);
        try {
          await api("/api/lexicon/add", { kind: "word", key: term, value: val });
          S.lex = null;
          toast(`'${term}' → '${val}' disimpan ke Kamus`);
          doPreview();
        } catch (e) { toast(e.message, true); }
      };
    });
    return r;
  } catch (e) { if (!silent) toast(e.message, true); return null; }
}

async function savePreset() {
  const name = prompt("Nama preset baru (huruf kecil, tanpa spasi), mis. narator_tutorial_v31:");
  if (!name) return;
  const label = prompt("Label tampilan:", name) || name;
  try {
    const r = await api("/api/presets/save", { name, label, params: params() });
    toast(`Preset '${r.saved}' disimpan (cadangan: ${r.backup})`);
    const cur = params();
    S.init = await api("/api/init");
    $("#preset").innerHTML = Object.entries(S.init.presets).map(([k, v]) => `<option value="${esc(k)}">${esc(v.label || k)}${v._webui ? " ★" : ""}</option>`).join("");
    $("#preset").value = r.saved;
    applyPreset(r.saved, { ...cur.overrides, q_boost: cur.q_boost, e_boost: cur.e_boost });
    saveDraft();
  } catch (e) { toast(e.message, true); }
}

// ------------------------------------------------------------------ render / job
async function startRender(dry, forceFull = false) {
  const p = { ...params(), force_full: Boolean(forceFull) };
  if (!p.text.trim()) return toast("Naskah masih kosong", true);
  const warmReady = Boolean(S.session?.active && S.session?.worker_ready);
  if (!dry) {
    const pv = await doPreview(false);
    const audit = pv?.audit;
    if (audit?.status === "red") {
      const msg = (audit.blockers || []).map((b) => "• " + b.message).join("\n");
      if (!confirm(`⚠️ PRA-AUDIT MERAH! Naskah masih punya masalah kritis:\n\n${msg}\n\nSangat disarankan perbaiki dulu (0 CCU). Tetap paksa lanjut render?`)) return;
    } else if (!warmReady) {
      const msg = p.keep_warm
        ? `${forceFull ? "Render SEMUA chunk (abaikan cache)" : "Nyalakan sesi Colab T4 hangat"} (1× OAuth, tetap aktif untuk revisi cepat; auto-mati ${p.idle_timeout_min}m idle / maks 60m)?\n\nCCU terpakai selama sesi aktif.`
        : `${forceFull ? "Render SEMUA chunk (abaikan cache)" : "Render sekarang"} dengan Colab T4?\n\nCCU terpakai. Colab otomatis dimatikan di akhir.`;
      if (!confirm(msg)) return;
    }
  }
  try {
    await api("/api/render", { params: p, dry_run: dry });
    const startMsg = dry
      ? "Uji kering dimulai"
      : warmReady
        ? "Revisi cepat dikirim ke sesi Colab hangat"
        : (forceFull ? "Render penuh dimulai" : "Render dimulai — Colab dinyalakan");
    toast(startMsg);
    $("#results").classList.add("hidden");
    if (!dry) {
      refreshColab(true);
      pollSession();
    }
    pollJob(true);
  } catch (e) { toast(e.message, true); }
}
async function rerenderSingleChunk(slotId, defaultSeed = 1500) {
  if (!slotId) return;
  try {
    await api("/api/chunk/rerender", {
      slot_id: slotId,
      default_seed: Number(defaultSeed) || 1500,
      start_render: true,
      params: params(),
      dry_run: false,
    });
    toast("Render ulang chunk dipilih dimulai");
    pollSession();
    pollJob(true);
  } catch (e) { toast(e.message, true); }
}
async function pollSession() {
  clearTimeout(S.sessionTimer);
  let active = false;
  try {
    const s = await api("/api/session/status");
    S.session = s;
    active = Boolean(s.active);
    const bar = $("#warmBar");
    const txt = $("#warmStatusText");
    const btnStop = $("#btnStopSession");
    const btnRender = $("#btnRender");
    if (bar && txt && btnStop) {
      if (s.active) {
        bar.classList.remove("hidden");
        bar.classList.add("active");
        btnStop.classList.remove("hidden");
        const stateTxt = s.job_busy ? "Sedang render…" : "Siap revisi cepat";
        txt.textContent = `🟢 Sesi hangat aktif (${stateTxt}) · model ${s.model_key || "-"} · ${s.jobs_completed || 0} job · ${s.cached_chunks_count || 0} chunk ter-cache · auto-mati idle ${fmtSec(s.idle_remaining_sec)} · batas sesi ${fmtSec(s.session_remaining_sec)}`;
      } else {
        bar.classList.add("hidden");
        bar.classList.remove("active");
        btnStop.classList.add("hidden");
        txt.textContent = "";
      }
    }
    if (btnRender) {
      btnRender.textContent = s.active && s.worker_ready ? "▶ Render Cepat (Sesi Hangat)" : "▶ Render";
    }
  } catch (_) {
    /* abaikan error polling sementara */
  }
  S.sessionTimer = setTimeout(pollSession, active ? 3000 : 15000);
}
async function stopWarmSession() {
  if (!confirm("Akhiri sesi hangat dan matikan Colab sekarang (verifikasi 0.00/hr)?")) return;
  const barBtn = $("#btnStopSession");
  const inlineBtn = $("#btnStopSessionInline");
  if (barBtn) barBtn.disabled = true;
  if (inlineBtn) inlineBtn.disabled = true;
  try {
    const r = await api("/api/session/stop", {});
    toast(r.verified ? "Sesi diakhiri — Colab mati terverifikasi (0.00/hr)" : "Belum terverifikasi mati, cek lagi!", !r.verified);
  } catch (e) {
    toast(e.message, true);
  } finally {
    if (barBtn) barBtn.disabled = false;
    if (inlineBtn) inlineBtn.disabled = false;
  }
  pollSession();
  refreshColab();
}
async function cancelJob() {
  if (!confirm("Batalkan job? Colab tetap akan dimatikan.")) return;
  try { await api("/api/job/cancel", {}); toast("Membatalkan…"); } catch (e) { toast(e.message, true); }
}
async function oauthContinue() {
  try { await api("/api/job/oauth-continue", {}); toast("Melanjutkan mount Drive…"); } catch (e) { toast(e.message, true); }
}

const ACTIVE = ["queued", "running", "need_oauth"];
async function pollJob(immediate = false) {
  clearTimeout(S.pollTimer);
  let job;
  try { job = await api("/api/job"); } catch (_) { S.pollTimer = setTimeout(pollJob, 4000); return; }
  renderJob(job);
  const active = ACTIVE.includes(job.status);
  if (active && !job.dry_run) {
    const nowMs = Date.now();
    if (!S.lastJobStatus || !ACTIVE.includes(S.lastJobStatus) || nowMs - S.lastColabPollAt >= 30000) {
      refreshColab(true);
    }
  }
  if (S.lastJobStatus && ACTIVE.includes(S.lastJobStatus) && !active) {
    refreshColab();
    pollSession();
    doPreview(true);
    toast(job.status === "done" ? "Selesai! Hasil siap didengar." : `Job ${job.status}: ${job.error || ""}`, job.status !== "done");
  }
  S.lastJobStatus = job.status;
  if (active) S.pollTimer = setTimeout(pollJob, 2000);
}

function renderJob(job) {
  const active = ACTIVE.includes(job.status);
  $("#btnRender").disabled = active;
  $("#btnDry").disabled = active;
  $("#btnCancel").classList.toggle("hidden", !active);
  if (job.status === "idle") { $("#steps").innerHTML = ""; $("#jobMeta").textContent = ""; return; }

  $("#jobMeta").textContent = `${job.dry_run ? "[UJI KERING] " : ""}${job.id} · ${job.status} · ${fmtSec(job.elapsed_sec)}`;
  $("#steps").innerHTML = job.steps.map((s) => `<li class="${s.state}">${esc(s.label)}<span class="note">${esc(s.note || "")}</span></li>`).join("");

  const ob = $("#oauthBox");
  if (job.status === "need_oauth" && job.oauth_url) {
    if ($("#oauthUrl").value !== job.oauth_url) { $("#oauthUrl").value = job.oauth_url; $("#oauthOpen").href = job.oauth_url; }
    ob.classList.remove("hidden");
  } else ob.classList.add("hidden");

  const ri = job.render_info || {};
  const pw = $("#progressWrap");
  if (active && job.total_chunks) {
    pw.classList.remove("hidden");
    const done = job.steps.filter((s) => s.state === "done").length;
    const chunkFrac = ri.chunks_done ? Math.min(1, ri.chunks_done / job.total_chunks) : 0;
    $("#progressBar").style.width = `${Math.min(100, ((done + chunkFrac) / job.steps.length) * 100)}%`;
  } else pw.classList.add("hidden");

  const logs = [...(job.logs || [])];
  if (ri.remote_tail && active) logs.push("--- log VM (ekor) ---", ...ri.remote_tail);
  const pre = $("#log");
  const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 20;
  pre.textContent = logs.join("\n");
  if (atBottom) pre.scrollTop = pre.scrollHeight;

  if (!active) renderResults(job);
}

function audioRow(job, key, label) {
  const f = job.outputs?.[key];
  if (!f) return "";
  const url = `/out/${encodeURIComponent(job.id)}/${encodeURIComponent(f)}`;
  return `<div class="audio-row"><span>${esc(label)}<br><span class="muted small">${esc(f)}</span></span>
    <audio controls preload="metadata" src="${url}"></audio><a class="btn small" href="${url}" download>Unduh</a></div>`;
}
function renderResults(job) {
  const box = $("#results");
  const m = job.metrics || {};
  const r = m.render || {};
  const ms = m.mastering || {};
  const sd = job.shutdown || {};
  let html = "";
  if (job.error) html += `<p class="err">⚠ ${esc(job.error)}</p>`;
  html += audioRow(job, "raw_mp3", "🎧 Dengar cepat (MP3 128k)") + audioRow(job, "master_mp3", "🎚️ Versi mastering (-14 LUFS)");
  if (job.outputs?.raw_wav) html += `<p class="muted small">🎬 <b>Bahan editing (WAV asli tanpa loudnorm):</b> <a href="/out/${encodeURIComponent(job.id)}/${encodeURIComponent(job.outputs.raw_wav)}" download>${esc(job.outputs.raw_wav)}</a></p>`;
  const kv = [];
  if (r.total_duration_sec != null) {
    const retriesTxt = r.total_attempts_paid != null ? `${r.total_retries_paid ?? r.total_retries} (${r.total_attempts_paid} percobaan)` : `${r.total_retries}`;
    kv.push(["Durasi", fmtSec(r.total_duration_sec)], ["Tempo", `${r.overall_wpm} WPM`], ["Rentang nada", `${r.range_semitone} st`], ["Akurasi kata (chunk)", r.mean_chunk_word_similarity], ["Retry / flag", `${retriesTxt} / ${r.total_hallucination_flags}`]);
    if (r.cache_hits != null || r.cache_misses != null) kv.push(["Cache", `${r.cache_hits ?? 0} hit · ${r.cache_misses ?? 0} baru`]);
    if (r.elapsed_sec != null) kv.push(["Waktu GPU VM", fmtSec(r.elapsed_sec)]);
    if (r.needs_review_count) kv.push(["Perlu cek telinga", `${r.needs_review_count} chunk`]);
  }
  if (ms.profile) {
    kv.push(["Loudness", ms.integrated_lufs != null ? `${ms.integrated_lufs} LUFS` : "-"], ["True Peak / LRA", `${ms.true_peak_dbtp ?? "-"} dBTP · LRA ${ms.lra_lu ?? "-"}`], ["Gerbang mastering", ms.gates_passed ? "LOLOS (2-pass)" : `GAGAL (${(ms.gate_failures || []).join("; ")})`], ["Dada 80–220 Hz", `${ms.body_delta_db > 0 ? "+" : ""}${ms.body_delta_db} dB`], ["Sibilance 5–9 kHz", `${ms.sib_peak_delta_db} dB`], ["Flat factor", ms.flat_factor]);
  }
  if (job.ccu_used != null) kv.push(["CCU terpakai", job.ccu_used], ["Saldo akhir", job.ccu_after]);
  if (job.metrics?.wall_sec) kv.push(["Total waktu", fmtSec(job.metrics.wall_sec)]);
  if (kv.length) html += `<div class="kv">${kv.map(([k, v]) => `<div>${esc(k)}<b>${esc(v)}</b></div>`).join("")}</div>`;
  if (job.session_kept_alive) {
    html += `<div class="warm-bar active"><span>🟢 Sesi Colab hangat tetap aktif — edit naskah atau klik <b>↻ Ulang chunk</b> untuk revisi cepat tanpa OAuth ulang.</span><button type="button" class="btn danger small" id="btnStopSessionInline">⏹ Selesai? Matikan Colab Sekarang</button></div>`;
  }
  if (sd.checked_at) {
    html += sd.verified
      ? `<p class="ok-text">✔ Colab mati terverifikasi: No active sessions · Usage rate 0.00/hr${sd.balance != null ? ` · saldo ${sd.balance} CCU` : ""}</p>`
      : `<p class="err">✖ Colab BELUM terverifikasi mati — tekan "Darurat: Matikan Colab".</p>`;
  }
  const chunkRows = (m.all_chunks && m.all_chunks.length) ? m.all_chunks : (m.low_chunks || []);
  if (chunkRows.length) {
    html += `<details open><summary>Daftar per chunk (${chunkRows.length} chunk · cek hasil ASR &amp; render ulang satuan)</summary><table class="lex"><tr><th>#</th><th>Teks chunk</th><th>Terdengar (ASR)</th><th>Skor</th><th>Aksi</th></tr>${chunkRows.map((c) => {
      const warn = c.needs_review || (c.word != null && c.word < 0.95);
      const cacheTag = c.from_cache ? ' <span class="tag ok-tag cache-hit-tag">cache</span>' : "";
      return `<tr class="${warn ? "row-warn" : ""}"><td>${c.s}.${c.c}${cacheTag}${warn ? ' <span class="tag warn-tag">cek</span>' : ""}</td><td>${markE(c.tts)}</td><td>${esc(c.asr)}</td><td>${c.word ?? "-"}</td><td><button class="btn small" data-rerender-slot="${esc(c.slot_id || "")}" data-rerender-seed="${esc(c.chunk_seed ?? 1500)}">↻ Ulang chunk</button></td></tr>`;
    }).join("")}</table></details>`;
  }
  box.innerHTML = html;
  box.classList.toggle("hidden", !html);
  const inlineStop = $("#btnStopSessionInline", box);
  if (inlineStop) inlineStop.onclick = stopWarmSession;
  $$("[data-rerender-slot]", box).forEach((btn) => {
    btn.onclick = () => rerenderSingleChunk(btn.dataset.rerenderSlot, btn.dataset.rerenderSeed);
  });
}

// ------------------------------------------------------------------ colab status
async function refreshColab(silent = false) {
  S.lastColabPollAt = Date.now();
  const pill = $("#colabPill");
  if (!silent) { pill.textContent = "Colab: cek…"; pill.className = "colab-pill"; }
  try {
    const s = await api("/api/colab/status");
    const idle = s.no_sessions && s.rate_zero;
    pill.textContent = `Colab: ${idle ? "mati · 0.00/hr" : "AKTIF"} · ${s.balance ?? "?"} CCU`;
    pill.className = "colab-pill " + (idle ? "ok" : "busy");
    pill.title = `${s.sessions_text}\n${s.usage_text}\n(${s.checked_at})`;
  } catch (e) { if (!silent) { pill.textContent = "Colab: gagal cek"; pill.title = e.message; } }
}
async function emergencyStop() {
  if (!confirm("Jalankan colab stop --all sekarang? (Job berjalan akan dibatalkan)")) return;
  const pill = $("#colabPill");
  pill.textContent = "Mematikan Colab…";
  try {
    const r = await api("/api/colab/stop", {});
    toast(r.verified ? "Colab mati terverifikasi (0.00/hr)" : "Belum terverifikasi mati, cek lagi!", !r.verified);
  } catch (e) { toast(e.message, true); }
  refreshColab();
}

// ------------------------------------------------------------------ kamus
const LEX_HELP = {
  word: "Ganti kata/singkatan utuh sebelum dibaca model. Kunci huruf BESAR = cocok persis (mis. AI → É ai); huruf kecil = tidak peka huruf besar.",
  phrase: "Ganti frasa beberapa kata (diproses lebih dulu, frasa terpanjang dulu).",
  etaling: "Kata dengan e-taling /e/: tulis bentuk lengkap dengan é (mis. sepele → sepélé). Kunci huruf kecil; akhiran -nya/-ku/-mu/-lah/-kah otomatis ikut.",
};
async function loadLex() {
  try { S.lex = await api("/api/lexicon"); switchLex(S.lexKind); } catch (e) { toast(e.message, true); }
}
function switchLex(kind) {
  if ((S.lexDirty || S.lexRows.some((r) => r.dirty)) && !confirm("Ada perubahan belum disimpan. Tinggalkan?")) return;
  S.lexDirty = false;
  S.lexKind = kind;
  $$(".segbtn").forEach((b) => b.classList.toggle("active", b.dataset.kind === kind));
  $("#lexHelp").textContent = LEX_HELP[kind];
  S.lexRows = Object.entries(S.lex[kind] || {}).map(([k, v]) => ({ k, v, dirty: false }));
  renderLexRows();
}
function renderLexRows() {
  const f = $("#lexFilter").value.trim().toLowerCase();
  const tb = $("#lexBody");
  const rows = S.lexRows.map((r, i) => ({ r, i })).filter(({ r }) => !f || r.k.toLowerCase().includes(f) || r.v.toLowerCase().includes(f));
  tb.innerHTML = rows.map(({ r, i }) => `<tr data-i="${i}" class="${r.dirty ? "dirty" : ""}">
    <td><input value="${esc(r.k)}" data-f="k"></td><td><input value="${esc(r.v)}" data-f="v"></td>
    <td><button class="btn small danger" data-del="${i}">✕</button></td></tr>`).join("");
  $("#lexCount").textContent = `${S.lexRows.length} entri${f ? ` · tampil ${rows.length}` : ""}`;
  $$("input", tb).forEach((inp) => inp.addEventListener("input", () => {
    const tr = inp.closest("tr"); const row = S.lexRows[+tr.dataset.i];
    row[inp.dataset.f] = inp.value; row.dirty = true; tr.classList.add("dirty");
  }));
  $$("[data-del]", tb).forEach((b) => (b.onclick = () => { S.lexRows.splice(+b.dataset.del, 1); S.lexDirty = true; renderLexRows(); }));
}
async function saveLex() {
  const entries = {};
  const dup = [];
  for (const r of S.lexRows) {
    const k = r.k.trim(), v = r.v.trim();
    if (!k || !v) continue;
    if (entries[k] !== undefined) dup.push(k);
    entries[k] = v;
  }
  if (dup.length && !confirm(`Kunci ganda (yang terakhir dipakai): ${dup.slice(0, 8).join(", ")}. Lanjut simpan?`)) return;
  try {
    const r = await api("/api/lexicon", { kind: S.lexKind, entries });
    toast(`Tersimpan ${r.saved} entri (cadangan: ${r.backup})`);
    S.lex = await api("/api/lexicon");
    S.lexRows = Object.entries(S.lex[S.lexKind] || {}).map(([k, v]) => ({ k, v, dirty: false }));
    S.lexDirty = false;
    renderLexRows();
  } catch (e) { toast(e.message, true); }
}
async function lexTest() {
  const t = $("#lexTest").value.trim();
  if (!t) return;
  try {
    const r = await api("/api/preview", { ...params(), text: t });
    $("#lexTestOut").innerHTML = "→ " + r.chunks.map((c) => markE(c.tts_text)).join(" ⏐ ") + `<br><span class="small">(memakai kamus yang sudah DISIMPAN)</span>`;
  } catch (e) { toast(e.message, true); }
}

// ------------------------------------------------------------------ riwayat
async function loadHistory() {
  try {
    const items = await api("/api/jobs");
    $("#history").innerHTML = items.length ? items.map((j) => {
      const r = j.metrics?.render || {};
      const files = Object.entries(j.outputs || {}).filter(([k]) => k.endsWith("mp3")).map(([k, f]) => {
        const url = `/out/${encodeURIComponent(j.id)}/${encodeURIComponent(f)}`;
        return `<div class="audio-row"><span class="small">${esc(k === "master_mp3" ? "Mastering" : "Mentah")}<br><span class="muted">${esc(f)}</span></span><audio controls preload="none" src="${url}"></audio><a class="btn small" href="${url}" download>Unduh</a></div>`;
      }).join("");
      return `<div class="hist-item"><div class="head"><b>${esc(j.id)}</b>
        <span><span class="badge ${esc(j.status)}">${esc(j.status)}</span> ${j.dry_run ? '<span class="badge">uji kering</span>' : ""}</span></div>
        <div class="muted small">${esc(j.started_at)} · preset ${esc(j.render_info?.preset || j.params?.preset || "-")} · ${r.total_duration_sec ? fmtSec(r.total_duration_sec) + " · " + r.overall_wpm + " WPM · " : ""}CCU ${j.ccu_used ?? "-"}${j.error ? ` · <span class="err">${esc(j.error.slice(0, 160))}</span>` : ""}</div>
        ${files}</div>`;
    }).join("") : `<p class="muted">Belum ada riwayat.</p>`;
  } catch (e) { toast(e.message, true); }
}

init().catch((e) => toast("Gagal memuat: " + e.message, true));
