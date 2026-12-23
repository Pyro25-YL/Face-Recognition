/* ==========================================================================
   FaceScan frontend
   Browser  ->  POST /api/predict (server.js)  ->  API model SVM kamu
   Respons yang diharapkan dari model:
   { label, confidence (0..1), box?: [x,y,w,h], probabilities?: {nama: p} }
   box memakai piksel pada gambar yang dikirim (maks. MAX_SIZE).
   ========================================================================== */
const CFG = {
  MAX_SIZE: 640,
  JPEG_QUALITY: 0.85,
  LIVE_INTERVAL_MS: 500,
  HISTORY_MAX: 8,
};
let threshold = 0.6;
let revision = 0;
let modelStatus = new Map();
let configDemo = false;
let detectorStatus = "";
let captureBusy = false;

const $ = (id) => document.getElementById(id);
const el = {
  seg: document.querySelector(".seg"),
  modelSelect: $("modelSelect"), modelNote: $("modelNote"),
  cameraSelect: $("cameraSelect"), cameraSettings: $("cameraSettings"), refreshCameras: $("refreshCameras"),
  scoreCaption: $("scoreCaption"), thresholdPanel: $("thresholdPanel"),
  tabUpload: $("tabUpload"), tabCamera: $("tabCamera"),
  stage: $("stage"), video: $("video"), view: $("view"), overlay: $("overlay"),
  emptyIcon: $("emptyIcon"), emptyTitle: $("emptyTitle"), emptyHint: $("emptyHint"),
  file: $("file"),
  ctlUpload: $("ctlUpload"), ctlCamera: $("ctlCamera"),
  btnPredict: $("btnPredict"), btnPick: $("btnPick"), btnClear: $("btnClear"),
  btnCam: $("btnCam"), btnSnap: $("btnSnap"), live: $("live"),
  chip: $("chip"),
  ringFg: $("ringFg"), rConf: $("rConf"), rLabel: $("rLabel"), rMeta: $("rMeta"), rProbs: $("rProbs"),
  th: $("th"), thVal: $("thVal"),
  hist: $("hist"), clearHist: $("clearHist"),
  toast: $("toast"),
};

const ICON_IMG = '<path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M5 16v2.5A1.5 1.5 0 0 0 6.5 20h11a1.5 1.5 0 0 0 1.5-1.5V16"/>';
const ICON_CAM = '<path d="M4 8.5A1.5 1.5 0 0 1 5.5 7h2l1.2-2h6.6l1.2 2h2A1.5 1.5 0 0 1 20 8.5v9a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 17.5z"/><circle cx="12" cy="13" r="3.2"/>';
const RING_LEN = 2 * Math.PI * 52;

/* ---------- util ---------- */
let toastTimer;
function toast(msg, isErr = false) {
  el.toast.textContent = msg;
  el.toast.classList.toggle("err", isErr);
  el.toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.toast.classList.remove("show"), isErr ? 5000 : 2500);
}
const toBlob = (canvas) => new Promise((r) => canvas.toBlob(r, "image/jpeg", CFG.JPEG_QUALITY));
const pct = (v) => Math.round(v * 100) + "%";

function getSelectedModel() {
  const opt = el.modelSelect.selectedOptions[0];
  return {
    id: el.modelSelect.value,
    name: opt ? opt.textContent : el.modelSelect.value,
  };
}

function updateModelNote() {
  const id = el.modelSelect.value;
  const state = modelStatus.get(id);
  const ovo = !configDemo && id === "svm-manual-smo";
  el.thresholdPanel.classList.toggle("hidden", ovo);
  el.scoreCaption.textContent = ovo ? "Skor OVO" : id === "arcface-r50" && !configDemo ? "Cosine" : "Keyakinan";
  let note = ovo ? "Closed-set: skor OVO, bukan probabilitas. Tidak menolak wajah asing."
    : id === "arcface-r50" && !configDemo ? "Cosine similarity; ambang hanya untuk uji coba, belum dikalibrasi." : "";
  if (configDemo) note = "Mode demo: hasil simulasi, bukan inferensi model.";
  if (state?.ready === false) note = "Belum siap: " + (state.reason || "Model belum aktif.") + " " + note;
  if (detectorStatus && !configDemo) note += " · " + detectorStatus;
  el.modelNote.textContent = note;
}
async function loadStatus() {
  try {
    const response = await fetch("/api/config");
    if (!response.ok) throw new Error("Status server gagal");
    const cfg = await response.json();
    configDemo = cfg.demo;
    detectorStatus = cfg.detector || "";
    if (Array.isArray(cfg.models) && cfg.models.length) {
      const prev = el.modelSelect.value;
      modelStatus = new Map(cfg.models.map(m => [m.id,m]));
      const options = cfg.models.map(m => [m.id, m.name + (m.ready === false ? " (belum siap)" : "")]);
      const oldOptions = [...el.modelSelect.options].map(o => [o.value, o.textContent]);
      if (JSON.stringify(options) !== JSON.stringify(oldOptions)) {
        el.modelSelect.replaceChildren(...options.map(([id, label]) => new Option(label, id)));
        if (modelStatus.has(prev)) el.modelSelect.value = prev;
      }
    }
    const ready = cfg.models?.some(m => m.ready);
    el.chip.className = "chip " + (cfg.demo ? "demo" : ready ? "ok" : "err");
    el.chip.querySelector("span").textContent = cfg.demo ? "Mode demo" : ready ? "Model terhubung" : "Model belum siap";
    updateModelNote();
  } catch {
    el.chip.className = "chip err";
    el.chip.querySelector("span").textContent = "Server tidak terjangkau";
  }
}
el.modelSelect.onchange = () => {
  revision++;
  resetResult();
  clearOverlay();
  updateModelNote();
  toast("Model aktif: " + getSelectedModel().name);
};
async function predict(blob) {
  const selected = getSelectedModel();
  const t0 = performance.now();
  const fd = new FormData();
  fd.append("model", selected.id);
  fd.append("image", blob, "frame.jpg");
  const resp = await fetch("/api/predict", { method: "POST", body: fd });
  let data = {};
  try { data = await resp.json(); } catch { /* abaikan */ }
  if (!resp.ok) throw new Error(data.error || "Server membalas status " + resp.status);
  data._ms = Math.round(performance.now() - t0);
  data._modelName = data.modelName || selected.name;
  return data;
}

/* ---------- tampilan hasil ---------- */
function setRing(conf, cls) {
  el.ringFg.style.strokeDashoffset = RING_LEN * (1 - conf);
  el.ringFg.style.stroke = cls === "ok" ? "var(--ok)" : cls === "warn" ? "var(--warn)" : "var(--muted)";
}

function resetResult() {
  setRing(0, "");
  el.rConf.textContent = "-";
  el.rLabel.className = "name";
  el.rLabel.textContent = "Menunggu input";
  el.rMeta.textContent = "Unggah gambar atau nyalakan kamera untuk memulai.";
  el.rProbs.innerHTML = "";
}

function showResult(res) {
  const raw = res.scoreType === "ovo" || res.scoreType === "cosine";
  if (raw) {
    const hasFace = res.label != null && res.label !== "";
    const score = Number(res.score);
    const known = hasFace && (res.scoreType === "ovo" || score >= threshold);
    const ovo = res.scoreType === "ovo";
    setRing(hasFace ? Math.max(0, Math.min(1, ovo ? score / (10/3) : score)) : 0, known ? "ok" : "warn");
    el.rConf.textContent = hasFace ? score.toFixed(3) : "-";
    el.scoreCaption.textContent = ovo ? "Skor OVO" : "Cosine";
    el.rLabel.className = "name " + (known ? "ok" : "warn");
    el.rLabel.textContent = !hasFace ? "Wajah tidak terdeteksi" : known ? (ovo ? "Prediksi: " : "") + res.label : "Di bawah ambang";
    el.rMeta.textContent = res._modelName + " · " + res._ms + " ms" + (res.detail ? " · " + res.detail : "");
    el.rProbs.replaceChildren();
    Object.entries(res.scores || {}).sort((a,b) => b[1]-a[1]).forEach(([name, value]) => {
      const row = document.createElement("div");
      row.className = "prob";
      row.innerHTML = '<span></span><div class="bar"><i></i></div><b></b>';
      row.children[0].textContent = name;
      row.children[2].textContent = Number(value).toFixed(3);
      row.querySelector("i").style.width = Math.max(0, Math.min(100, (ovo ? value/(10/3) : value)*100)) + "%";
      el.rProbs.appendChild(row);
    });
    return {hasFace, known, conf: score, displayScore: score.toFixed(3)};
  }
  const hasFace = res.label !== null && res.label !== undefined && res.label !== "";
  const conf = hasFace ? Math.max(0, Math.min(1, Number(res.confidence) || 0)) : 0;
  const known = hasFace && conf >= threshold;
  const cls = known ? "ok" : "warn";

  setRing(conf, hasFace ? cls : "");
  el.rConf.textContent = hasFace ? pct(conf) : "-";
  el.rLabel.className = "name " + (hasFace ? cls : "");
  el.rLabel.textContent = !hasFace ? "Wajah tidak terdeteksi" : known ? res.label : "Tidak dikenali";
  const modelText = res._modelName ? res._modelName + " · " : "";
  el.rMeta.textContent = hasFace
    ? modelText + (known ? "Cocok dengan data latih" : "Di bawah ambang " + pct(threshold)) + " · " + res._ms + " ms"
    : modelText + "Coba gambar lain dengan wajah yang lebih jelas.";

  el.rProbs.innerHTML = "";
  if (res.probabilities) {
    Object.entries(res.probabilities).sort((a, b) => b[1] - a[1]).slice(0, 3).forEach(([n, p]) => {
      const row = document.createElement("div");
      row.className = "prob";
      row.innerHTML = '<span></span><div class="bar"><i></i></div><b></b>';
      row.children[0].textContent = n;
      row.querySelector("i").style.width = (p * 100).toFixed(1) + "%";
      row.children[2].textContent = pct(p);
      el.rProbs.appendChild(row);
    });
  }
  return { hasFace, known, conf };
}

/* kotak wajah di canvas overlay; letterbox mengikuti object-fit: contain */
function drawBox(res, srcW, srcH, mirror, known) {
  const c = el.overlay;
  const cw = c.clientWidth, ch = c.clientHeight;
  c.width = cw; c.height = ch;
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, cw, ch);
  if (!res || !Array.isArray(res.box) || res.box.length < 4) return;

  const s = Math.min(cw / srcW, ch / srcH);
  const ox = (cw - srcW * s) / 2, oy = (ch - srcH * s) / 2;
  let [x, y, w, h] = res.box;
  if (mirror) x = srcW - (x + w);
  x = ox + x * s; y = oy + y * s; w *= s; h *= s;

  const color = known ? "#34d399" : "#fbbf24";
  ctx.lineWidth = 3;
  ctx.strokeStyle = color;
  ctx.shadowColor = color;
  ctx.shadowBlur = 12;
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, 10);
  ctx.stroke();
  ctx.shadowBlur = 0;

  const text = (known ? res.label : "Tidak dikenali") + "  " + (res.scoreType ? Number(res.score).toFixed(3) : pct(res.confidence || 0));
  ctx.font = "600 14px system-ui, sans-serif";
  const tw = ctx.measureText(text).width + 16;
  const ty = y - 30 < 0 ? y + 4 : y - 30;
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.roundRect(x, ty, tw, 26, 8);
  ctx.fill();
  ctx.fillStyle = "#0b0d14";
  ctx.fillText(text, x + 8, ty + 18);
}
const clearOverlay = () => {
  const c = el.overlay;
  c.getContext("2d").clearRect(0, 0, c.width, c.height);
};

/* ---------- riwayat ---------- */
let history = [];
function renderHistory() {
  el.hist.innerHTML = "";
  if (!history.length) {
    el.hist.innerHTML = '<li class="none">Belum ada prediksi.</li>';
    return;
  }
  history.forEach((h) => {
    const li = document.createElement("li");
    li.innerHTML = '<img alt=""><div class="h-info"><span class="h-name"></span><span class="h-model"></span></div><span class="h-conf"></span>';
    li.querySelector("img").src = h.thumb;
    li.querySelector(".h-name").textContent = h.name;
    li.querySelector(".h-model").textContent = h.model || "";
    li.querySelector(".h-conf").textContent = h.conf;
    el.hist.appendChild(li);
  });
}
function pushHistory(sourceCanvas, res, info) {
  if (!info.hasFace) return;
  const t = document.createElement("canvas");
  t.width = 60; t.height = 60;
  const sw = sourceCanvas.width, sh = sourceCanvas.height, m = Math.min(sw, sh);
  t.getContext("2d").drawImage(sourceCanvas, (sw - m) / 2, (sh - m) / 2, m, m, 0, 0, 60, 60);
  history.unshift({
    thumb: t.toDataURL("image/jpeg", 0.7),
    name: info.known ? res.label : "Tidak dikenali",
    model: res._modelName || getSelectedModel().name,
    conf: info.displayScore ?? pct(info.conf),
  });
  history = history.slice(0, CFG.HISTORY_MAX);
  renderHistory();
}
el.clearHist.onclick = () => { history = []; renderHistory(); };

/* ---------- ambang ---------- */
el.th.oninput = () => {
  threshold = el.th.value / 100;
  el.thVal.textContent = el.th.value + "%";
};

/* ---------- tab ---------- */
let mode = "upload";
function setMode(next) {
  revision++;
  mode = next;
  const up = next === "upload";
  el.seg.classList.toggle("cam", !up);
  el.tabUpload.classList.toggle("active", up);
  el.tabCamera.classList.toggle("active", !up);
  el.tabUpload.setAttribute("aria-selected", up);
  el.tabCamera.setAttribute("aria-selected", !up);
  el.ctlUpload.classList.toggle("hidden", !up);
  el.ctlCamera.classList.toggle("hidden", up);
  el.cameraSettings.classList.toggle("hidden", up);
  if (!up) refreshCameraList();
  el.stage.classList.toggle("droppable", up);
  clearOverlay();
  if (up) {
    stopCamera();
    el.video.style.display = "none";
    el.view.style.display = upload.ready ? "block" : "none";
    el.overlay.style.display = upload.ready ? "block" : "none";
    el.stage.classList.toggle("has-media", upload.ready);
    el.emptyIcon.innerHTML = ICON_IMG;
    el.emptyTitle.textContent = "Belum ada gambar";
    el.emptyHint.textContent = "Seret foto wajah ke sini atau klik untuk memilih";
  } else {
    el.view.style.display = "none";
    el.video.style.display = stream ? "block" : "none";
    el.overlay.style.display = stream ? "block" : "none";
    el.stage.classList.toggle("has-media", !!stream);
    el.emptyIcon.innerHTML = ICON_CAM;
    el.emptyTitle.textContent = "Kamera belum menyala";
    el.emptyHint.textContent = "Tekan “Nyalakan kamera” dan izinkan akses";
  }
  resetResult();
}
el.tabUpload.onclick = () => mode !== "upload" && setMode("upload");
el.tabCamera.onclick = () => mode !== "camera" && setMode("camera");

function setBusy(b) {
  el.stage.classList.toggle("busy", b);
  el.stage.style.setProperty("--h", el.stage.clientHeight + "px");
}

/* ==========================================================================
   MODE UPLOAD
   ========================================================================== */
const upload = { ready: false, w: 0, h: 0 };

async function loadFile(file) {
  if (!file || !file.type.startsWith("image/")) return toast("File harus berupa gambar.", true);
  const loadRevision = ++revision;
  let bmp;
  try { bmp = await createImageBitmap(file); } catch { return toast("Gambar tidak bisa dibaca.", true); }
  if (mode !== "upload" || loadRevision !== revision) { bmp.close(); return; }
  const s = Math.min(1, CFG.MAX_SIZE / Math.max(bmp.width, bmp.height));
  upload.w = Math.round(bmp.width * s);
  upload.h = Math.round(bmp.height * s);
  el.view.width = upload.w; el.view.height = upload.h;
  el.view.getContext("2d").drawImage(bmp, 0, 0, upload.w, upload.h);
  bmp.close();
  upload.ready = true;
  el.view.style.display = "block";
  el.overlay.style.display = "block";
  el.stage.classList.add("has-media");
  clearOverlay();
  resetResult();
  el.btnPredict.disabled = false;
  el.btnClear.disabled = false;
}

el.btnPick.onclick = () => el.file.click();
el.file.onchange = () => { if (el.file.files[0]) loadFile(el.file.files[0]); el.file.value = ""; };
el.stage.addEventListener("click", () => { if (mode === "upload" && !upload.ready) el.file.click(); });
["dragenter", "dragover"].forEach((ev) =>
  el.stage.addEventListener(ev, (e) => { if (mode !== "upload") return; e.preventDefault(); el.stage.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) =>
  el.stage.addEventListener(ev, (e) => { e.preventDefault(); el.stage.classList.remove("over"); }));
el.stage.addEventListener("drop", (e) => {
  if (mode === "upload" && e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]);
});

el.btnPredict.onclick = async () => {
  if (!upload.ready) return;
  const requestRevision = revision;
  el.btnPredict.disabled = true;
  setBusy(true);
  try {
    const res = await predict(await toBlob(el.view));
    if (requestRevision !== revision || mode !== "upload") return;
    const info = showResult(res);
    drawBox(res, upload.w, upload.h, false, info.known);
    pushHistory(el.view, res, info);
  } catch (err) {
    toast("Gagal memprediksi: " + err.message, true);
  } finally {
    setBusy(false);
    el.btnPredict.disabled = !upload.ready;
  }
};

el.btnClear.onclick = () => {
  revision++;
  upload.ready = false;
  el.view.style.display = "none";
  el.overlay.style.display = "none";
  el.stage.classList.remove("has-media");
  el.btnPredict.disabled = true;
  el.btnClear.disabled = true;
  clearOverlay();
  resetResult();
};

/* ==========================================================================
   MODE KAMERA
   ========================================================================== */
let stream = null;
let liveOn = false;
let cameraRevision = 0;
let liveRevision = 0;
let cameraStarting = false;

async function refreshCameraList() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  try {
    const devices = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "videoinput");
    const current = stream?.getVideoTracks()[0]?.getSettings().deviceId || el.cameraSelect.value;
    el.cameraSelect.replaceChildren(new Option("Kamera default", ""));
    devices.forEach((d,i) => { if (d.deviceId) el.cameraSelect.add(new Option(d.label || "Kamera " + (i+1), d.deviceId)); });
    if ([...el.cameraSelect.options].some(o => o.value === current)) el.cameraSelect.value = current;
  } catch (err) { toast("Daftar kamera tidak tersedia: " + err.message, true); }
}
async function startCamera(deviceId = el.cameraSelect.value, resumeLive = false) {
  if (!navigator.mediaDevices?.getUserMedia)
    return toast("Kamera butuh localhost atau HTTPS, atau browser tidak mendukung.", true);
  const token = ++cameraRevision;
  revision++;
  cameraStarting = true;
  el.btnCam.disabled = true;
  try {
    const video = {width: {ideal:1280}, height:{ideal:720}};
    if (deviceId) video.deviceId = {exact:deviceId};
    else video.facingMode = "user";
    const newStream = await navigator.mediaDevices.getUserMedia({video, audio:false});
    if (token !== cameraRevision || mode !== "camera") {
      newStream.getTracks().forEach(t => t.stop()); return;
    }
    stream = newStream;
    el.video.srcObject = stream;
    el.video.style.display = "block";
    el.overlay.style.display = "block";
    el.stage.classList.add("has-media");
    el.btnCam.textContent = "Matikan kamera";
    el.btnSnap.disabled = false;
    el.live.disabled = false;
    stream.getVideoTracks()[0].addEventListener("ended", () => {
      if (stream === newStream) {stopCamera(); toast("Kamera terputus.", true);}
    });
    await refreshCameraList();
    if (resumeLive && stream === newStream) { el.live.checked = true; el.live.onchange(); }
  } catch (err) {
    if (token !== cameraRevision) return;
    const m = err.name === "NotAllowedError" ? "Izin kamera ditolak. Aktifkan lewat ikon gembok."
      : err.name === "NotFoundError" || err.name === "OverconstrainedError" ? "Kamera tidak ditemukan atau tidak tersedia."
      : "Gagal mengakses kamera: " + err.message;
    toast(m, true);
  } finally {
    if (token === cameraRevision) {cameraStarting = false; el.btnCam.disabled = false;}
  }
}
function stopCamera() {
  cameraRevision++; liveRevision++; revision++;
  cameraStarting = false;
  liveOn = false; el.live.checked = false;
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null; el.video.srcObject = null;
  el.video.style.display = "none";
  el.btnCam.disabled = false;
  el.btnCam.textContent = "Nyalakan kamera";
  el.btnSnap.disabled = true; el.live.disabled = true;
  if (mode === "camera") {
    el.overlay.style.display = "none";
    el.stage.classList.remove("has-media");
  }
  clearOverlay();
}
el.btnCam.onclick = () => stream ? (stopCamera(), resetResult()) : startCamera();
el.refreshCameras.onclick = refreshCameraList;
el.cameraSelect.onchange = async () => {
  if (!stream && !cameraStarting) return;
  const resume = liveOn;
  const deviceId = el.cameraSelect.value;
  stopCamera();
  resetResult();
  await startCamera(deviceId, resume);
};
navigator.mediaDevices?.addEventListener?.("devicechange", refreshCameraList);

async function captureAndPredict(saveHistory) {
  if (captureBusy) return;
  const vw = el.video.videoWidth, vh = el.video.videoHeight;
  if (!vw || !vh || !stream) return;
  const requestRevision = revision;
  captureBusy = true;
  const grab = document.createElement("canvas");
  const s = Math.min(1, CFG.MAX_SIZE / Math.max(vw,vh));
  const cw = Math.round(vw*s), ch = Math.round(vh*s);
  grab.width = cw; grab.height = ch;
  grab.getContext("2d").drawImage(el.video,0,0,cw,ch);
  try {
    const res = await predict(await toBlob(grab));
    if (requestRevision !== revision || !stream || mode !== "camera") return;
    const info = showResult(res);
    drawBox(res,cw,ch,true,info.known);
    if (saveHistory) pushHistory(grab,res,info);
  } finally { captureBusy = false; }
}
el.btnSnap.onclick = async () => {
  el.btnSnap.disabled = true; setBusy(true);
  try { await captureAndPredict(true); }
  catch (err) { toast("Gagal memprediksi: " + err.message,true); }
  finally { setBusy(false); el.btnSnap.disabled = !stream || liveOn; }
};
el.live.onchange = async () => {
  const token = ++liveRevision;
  revision++;
  liveOn = el.live.checked;
  el.btnSnap.disabled = liveOn || !stream;
  if (!liveOn) {clearOverlay(); return;}
  while (liveOn && stream && token === liveRevision) {
    try { await captureAndPredict(false); }
    catch (err) {
      if (token !== liveRevision) return;
      toast("Live berhenti: " + err.message,true);
      liveOn = false; el.live.checked = false; el.btnSnap.disabled = !stream;
      break;
    }
    await new Promise(r => setTimeout(r, CFG.LIVE_INTERVAL_MS));
  }
};
window.addEventListener("beforeunload", stopCamera);

/* ---------- init ---------- */
el.stage.classList.add("droppable");
el.emptyIcon.innerHTML = ICON_IMG;
el.video.style.display = "none";
el.view.style.display = "none";
el.overlay.style.display = "none";
renderHistory();
loadStatus();
setInterval(loadStatus, 10000);
