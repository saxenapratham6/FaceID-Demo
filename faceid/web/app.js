// FaceID Studio front end. Plain JS, no build step.
const $ = (id) => document.getElementById(id);
const state = {
  mode: "identify",
  info: null,
  people: [],
  points: [],
  query: null, // { x, y, color, best, born }
  shots: [],
  source: null, // "video" | "still"
  busy: false,
  auto: null,
  hits: new Map(),
};

// ---------------------------------------------------------------- helpers
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const body = res.headers.get("content-type")?.includes("json") ? await res.json() : null;
  if (!res.ok) throw new Error(body?.detail || `Request failed (${res.status})`);
  return body;
}

let toastTimer;
function toast(text, error = false) {
  const el = $("toast");
  el.textContent = text;
  el.className = "toast" + (error ? " error" : "");
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), 3200);
}

const initials = (name = "?") => name.split(/\s+/).map((w) => w[0]).join("").slice(0, 2).toUpperCase();
const ago = (t) => {
  const s = Math.max(0, Math.round(Date.now() / 1000 - t));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.round(s / 60)}m`;
  return `${Math.round(s / 3600)}h`;
};
const escapeHtml = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

function renderBarcode(el, values = [], color = "#7c5cff") {
  if (el.children.length !== values.length) el.innerHTML = values.map(() => "<i></i>").join("");
  [...el.children].forEach((bar, i) => {
    const v = values[i] || 0;
    bar.style.height = `${Math.max(6, Math.abs(v) * 100)}%`;
    bar.style.background = v >= 0 ? color : "rgba(148,163,255,0.35)";
  });
}

// ---------------------------------------------------------------- data
async function refresh() {
  const [info, people, map, events] = await Promise.all([
    api("/api/health"), api("/api/people"), api("/api/map"), api("/api/events?limit=25"),
  ]);
  state.info = info;
  $("stat-embedder").textContent = info.embedder;
  $("stat-dim").textContent = info.dim;
  $("stat-people").textContent = info.people;
  $("stat-samples").textContent = info.samples;
  $("stat-threshold").textContent = info.threshold.toFixed(2);
  $("gauge-tick").style.transform = `rotate(${info.threshold * 360}deg)`;
  state.people = people;
  setPoints(map.points);
  renderGallery();
  renderFeed(events);
}

// ---------------------------------------------------------------- camera and stage
const video = $("video");
const still = $("still");
const stage = $("stage");
const overlay = $("overlay");

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    toast("This browser can't open a camera here. Upload a photo instead.", true);
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 960, height: 720, facingMode: "user" } });
    video.srcObject = stream;
    showSource("video");
    $("btn-camera").textContent = "Camera on";
    $("btn-camera").disabled = true;
  } catch (err) {
    toast("Camera blocked. Allow it in the browser, or upload a photo.", true);
  }
}

function showSource(kind) {
  state.source = kind;
  video.hidden = kind !== "video";
  still.hidden = kind !== "still";
  $("stage-empty").hidden = true;
  clearOverlay();
}

function frameBlob() {
  return new Promise((resolve, reject) => {
    if (state.source !== "video" || !video.videoWidth) return reject(new Error("Start the camera first, or upload a photo."));
    const c = document.createElement("canvas");
    c.width = video.videoWidth;
    c.height = video.videoHeight;
    c.getContext("2d").drawImage(video, 0, 0);
    c.toBlob((b) => (b ? resolve(b) : reject(new Error("Couldn't grab a frame."))), "image/jpeg", 0.9);
  });
}

function flash() {
  stage.classList.remove("flash");
  void stage.offsetWidth;
  stage.classList.add("flash");
}

// Map image pixels to the stage, which shows the media with object-fit: cover.
function fitter(imgW, imgH) {
  const w = stage.clientWidth, h = stage.clientHeight;
  const scale = Math.max(w / imgW, h / imgH);
  const ox = (w - imgW * scale) / 2, oy = (h - imgH * scale) / 2;
  const mirrored = state.source === "video";
  return (box) => {
    let x = box.x * scale + ox;
    const y = box.y * scale + oy, bw = box.w * scale, bh = box.h * scale;
    if (mirrored) x = w - x - bw;
    return { x, y, w: bw, h: bh };
  };
}

let overlayAnim;
function clearOverlay() {
  cancelAnimationFrame(overlayAnim);
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);
}

function drawFaces(result) {
  cancelAnimationFrame(overlayAnim);
  const dpr = window.devicePixelRatio || 1;
  overlay.width = stage.clientWidth * dpr;
  overlay.height = stage.clientHeight * dpr;
  const ctx = overlay.getContext("2d");
  const fit = fitter(result.image.width, result.image.height);
  const start = performance.now();
  const frame = (now) => {
    const t = Math.min(1, (now - start) / 450);
    const e = 1 - Math.pow(1 - t, 3);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    result.faces.forEach((face) => {
      const b = fit(face.box);
      const color = face.accepted ? face.best.color : "#fb7185";
      const grow = 1.25 - 0.25 * e;
      const cx = b.x + b.w / 2, cy = b.y + b.h / 2;
      const w = b.w * grow, h = b.h * grow, x = cx - w / 2, y = cy - h / 2;
      const arm = Math.min(w, h) * 0.22;
      ctx.globalAlpha = e;
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.shadowColor = color;
      ctx.shadowBlur = 16;
      ctx.beginPath();
      [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]].forEach(([px, py, sx, sy]) => {
        ctx.moveTo(px + arm * sx, py);
        ctx.lineTo(px, py);
        ctx.lineTo(px, py + arm * sy);
      });
      ctx.stroke();
      ctx.shadowBlur = 0;
      ctx.fillStyle = color + "22";
      ctx.fillRect(x, y, w, h);
      const label = face.accepted ? `${face.best.name}  ${(face.best.score * 100).toFixed(0)}%` : "Unknown";
      ctx.font = "600 14px Inter, system-ui, sans-serif";
      const tw = ctx.measureText(label).width + 20;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.roundRect(x, y - 32, tw, 26, 8);
      ctx.fill();
      ctx.fillStyle = "#060914";
      ctx.fillText(label, x + 10, y - 14);
      ctx.globalAlpha = 1;
    });
    if (t < 1) overlayAnim = requestAnimationFrame(frame);
  };
  overlayAnim = requestAnimationFrame(frame);
}

// ---------------------------------------------------------------- identify
async function identify(blob, record = true) {
  if (state.busy) return;
  state.busy = true;
  stage.classList.add("scanning");
  if (record) flash();
  try {
    const form = new FormData();
    form.append("file", blob, "frame.jpg");
    const started = performance.now();
    const [result] = await Promise.all([
      api(`/api/identify?record=${record}`, { method: "POST", body: form }),
      new Promise((r) => setTimeout(r, record ? 650 : 0)), // let the scan animation breathe
    ]);
    result.round_ms = Math.round(performance.now() - started);
    showResult(result);
  } catch (err) {
    toast(err.message, true);
  } finally {
    stage.classList.remove("scanning");
    state.busy = false;
  }
}

function countUp(el, to, ms = 800) {
  const from = parseFloat(el.textContent) || 0;
  const start = performance.now();
  const step = (now) => {
    const t = Math.min(1, (now - start) / ms);
    el.textContent = Math.round(from + (to - from) * (1 - Math.pow(1 - t, 3)));
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function showResult(result) {
  const card = $("result");
  card.classList.remove("reveal");
  void card.offsetWidth;
  card.classList.add("reveal");
  drawFaces(result);
  const face = result.faces[0];
  const meter = $("gauge-meter");
  const badge = $("badge");
  const extra = result.faces.length > 1 ? ` · ${result.faces.length} faces` : "";
  $("result-meta").textContent = `${result.took_ms} ms on the server${extra}`;
  if (!face) {
    badge.textContent = "No face";
    badge.className = "badge unknown";
    $("who-name").textContent = "No face found";
    $("who-sub").textContent = "Face the camera, add some light, and try again.";
    meter.style.strokeDashoffset = 326.7;
    countUp($("gauge-value"), 0);
    $("ranking").innerHTML = "";
    renderBarcode($("query-barcode"), []);
    return;
  }
  const best = face.best;
  const score = best ? best.score : 0;
  const color = face.accepted ? best.color : "#fb7185";
  meter.style.stroke = color;
  meter.style.color = color;
  meter.style.strokeDashoffset = 326.7 * (1 - Math.max(0, Math.min(1, score)));
  countUp($("gauge-value"), Math.round(score * 100));
  badge.textContent = face.accepted ? "Match" : "Unknown";
  badge.className = "badge " + (face.accepted ? "match" : "unknown");
  if (face.accepted) {
    $("who-name").textContent = best.name;
    $("who-sub").textContent = face.margin != null
      ? `${(face.margin * 100).toFixed(0)} points clear of the next person.`
      : "The only person enrolled so far.";
  } else {
    $("who-name").textContent = "Unknown face";
    $("who-sub").textContent = best
      ? `Closest is ${best.name} at ${(best.score * 100).toFixed(0)}%, below the ${(result.threshold * 100).toFixed(0)}% bar.`
      : "Nobody is enrolled yet. Switch to Enroll to add someone.";
  }
  const thr = result.threshold;
  $("ranking").innerHTML = face.matches.slice(0, 4).map((m, i) => `
    <li style="animation-delay:${i * 70}ms">
      <div class="bar"><i style="background:${m.color}"></i><b class="thr" style="left:${thr * 100}%"></b><span>${escapeHtml(m.name)}</span></div>
      <span class="score">${m.score.toFixed(3)}</span>
    </li>`).join("");
  requestAnimationFrame(() => {
    [...$("ranking").querySelectorAll(".bar i")].forEach((bar, i) => {
      bar.style.width = `${Math.max(2, face.matches[i].score * 100)}%`;
    });
  });
  renderBarcode($("query-barcode"), face.signature, color);
  if (face.map) state.query = { ...face.map, color, best: face.accepted ? best.person_id : null, born: performance.now() };
  if (face.accepted) pulsePerson(best.person_id);
}

// ---------------------------------------------------------------- enroll
function addShot(blob) {
  if (state.shots.length >= 6) return toast("Six shots is plenty. Save, or remove some by reloading.");
  state.shots.push(blob);
  const img = document.createElement("img");
  img.src = URL.createObjectURL(blob);
  $("shots").appendChild(img);
}

async function saveEnroll() {
  const name = $("enroll-name").value.trim();
  if (!name) return toast("Type a name first.", true);
  if (!state.shots.length) return toast("Capture or add at least one photo.", true);
  const form = new FormData();
  form.append("name", name);
  state.shots.forEach((b, i) => form.append("files", b, `shot-${i}.jpg`));
  $("btn-save").disabled = true;
  try {
    const result = await api("/api/people", { method: "POST", body: form });
    toast(`Saved ${result.person.name} with ${result.added} photo${result.added > 1 ? "s" : ""}.`);
    state.shots = [];
    $("shots").innerHTML = "";
    $("enroll-name").value = "";
  } catch (err) {
    toast(err.message, true);
  } finally {
    $("btn-save").disabled = false;
  }
}

// ---------------------------------------------------------------- gallery
function renderGallery() {
  const g = $("gallery");
  const n = state.people.length;
  $("people-meta").textContent = n ? `${n} enrolled` : "";
  if (!n) {
    g.innerHTML = `<p class="empty-gallery">Nobody yet. Open Enroll, take three shots, and save.</p>`;
    return;
  }
  g.innerHTML = state.people.map((p, i) => `
    <article class="person" data-id="${p.id}" style="--c:${p.color};animation-delay:${i * 40}ms">
      <header>
        <img src="/api/people/${p.id}/thumb?v=${p.samples}" alt="" onerror="this.replaceWith(Object.assign(document.createElement('div'),{className:'ph',textContent:'${initials(p.name).replace(/'/g, "")}'}))" />
        <div><h4>${escapeHtml(p.name)}</h4><small>${p.samples} sample${p.samples === 1 ? "" : "s"} · ${state.info?.dim ?? ""}-d</small></div>
      </header>
      <div class="barcode"></div>
      <div class="actions">
        <label class="btn">Add photo<input type="file" accept="image/*" multiple hidden data-add="${p.id}" /></label>
        <button class="btn ghost" data-del="${p.id}">Remove</button>
      </div>
    </article>`).join("");
  g.querySelectorAll(".person").forEach((el, i) => renderBarcode(el.querySelector(".barcode"), state.people[i].signature, state.people[i].color));
}

function pulsePerson(id) {
  const el = document.querySelector(`.person[data-id="${id}"]`);
  if (!el) return;
  el.classList.remove("hit");
  void el.offsetWidth;
  el.classList.add("hit");
}

$("gallery").addEventListener("change", async (e) => {
  const id = e.target.dataset.add;
  if (!id || !e.target.files.length) return;
  const form = new FormData();
  [...e.target.files].forEach((f) => form.append("files", f, f.name));
  try {
    const r = await api(`/api/people/${id}/samples`, { method: "POST", body: form });
    toast(`Added ${r.added} photo${r.added > 1 ? "s" : ""} to ${r.person.name}.`);
  } catch (err) {
    toast(err.message, true);
  }
});

$("gallery").addEventListener("click", async (e) => {
  const id = e.target.dataset.del;
  if (!id) return;
  const person = state.people.find((p) => String(p.id) === id);
  if (!confirm(`Remove ${person?.name ?? "this person"} and their stored embeddings?`)) return;
  try {
    await api(`/api/people/${id}`, { method: "DELETE" });
  } catch (err) {
    toast(err.message, true);
  }
});

// ---------------------------------------------------------------- feed
function feedItem(ev, fresh = false) {
  const thumb = ev.has_thumb ? `<img class="av" src="/api/events/${ev.id}/thumb" alt="" />` : `<div class="av">${initials(ev.name || "?")}</div>`;
  const pct = ev.score != null ? `${(ev.score * 100).toFixed(0)}%` : "";
  const lines = {
    match: [`<b class="kind-match">Matched</b> <b>${escapeHtml(ev.name)}</b>`, `${pct} similar · ${ev.detail?.took_ms ?? "?"} ms`],
    unknown: [`<b class="kind-unknown">Unknown face</b>`, ev.detail?.nearest ? `closest was ${escapeHtml(ev.detail.nearest)} at ${pct}` : "nobody enrolled yet"],
    noface: [`<b class="kind-unknown">No face</b> in the frame`, "nothing to compare"],
    enroll: [`<b class="kind-enroll">Enrolled</b> <b>${escapeHtml(ev.name)}</b>`, `${ev.detail?.samples ?? 1} photo${(ev.detail?.samples ?? 1) > 1 ? "s" : ""} stored as embeddings`],
    delete: [`Removed <b>${escapeHtml(ev.name)}</b>`, "embeddings deleted"],
  }[ev.kind] || [ev.kind, ""];
  return `<li class="${fresh ? "fresh" : ""}">${thumb}<div class="line">${lines[0]}<small>${lines[1]}</small></div><time data-t="${ev.created_at}">${ago(ev.created_at)}</time></li>`;
}

function renderFeed(events) {
  $("feed").innerHTML = events.length ? events.map((e) => feedItem(e)).join("") : `<li><div class="av">·</div><div class="line">Quiet so far<small>scans and enrollments show up here live</small></div></li>`;
}

function pushFeed(ev) {
  const list = $("feed");
  if (list.children.length === 1 && !list.querySelector("time")) list.innerHTML = "";
  list.insertAdjacentHTML("afterbegin", feedItem(ev, true));
  while (list.children.length > 40) list.lastElementChild.remove();
}

setInterval(() => document.querySelectorAll("#feed time").forEach((t) => (t.textContent = ago(+t.dataset.t))), 5000);

// ---------------------------------------------------------------- embedding map
const mapCanvas = $("map");
function setPoints(points) {
  const old = new Map(state.points.map((p) => [`${p.person_id}:${p.i}`, p]));
  const counters = {};
  state.points = points.map((p) => {
    const i = (counters[p.person_id] = (counters[p.person_id] ?? -1) + 1);
    const prev = old.get(`${p.person_id}:${i}`);
    return { ...p, i, born: prev ? prev.born : performance.now(), sx: prev ? prev.sx : 0, sy: prev ? prev.sy : 0, seed: Math.random() * 6.28 };
  });
  $("legend").innerHTML = state.people.map((p) => `<span><i style="background:${p.color}"></i>${escapeHtml(p.name)}</span>`).join("");
}

function drawMap(now) {
  const dpr = window.devicePixelRatio || 1;
  const w = mapCanvas.clientWidth, h = mapCanvas.clientHeight;
  if (mapCanvas.width !== w * dpr || mapCanvas.height !== h * dpr) {
    mapCanvas.width = w * dpr;
    mapCanvas.height = h * dpr;
  }
  const ctx = mapCanvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const cx = w / 2, cy = h / 2, r = Math.min(w, h) * 0.4;
  const toXY = (p) => [cx + p.x * r * 1.35, cy - p.y * r];

  // rings
  ctx.strokeStyle = "rgba(148,163,255,0.08)";
  ctx.lineWidth = 1;
  for (let k = 1; k <= 3; k++) {
    ctx.beginPath();
    ctx.ellipse(cx, cy, (r * 1.35 * k) / 3, (r * k) / 3, 0, 0, Math.PI * 2);
    ctx.stroke();
  }

  if (!state.points.length) {
    ctx.fillStyle = "rgba(139,147,184,0.8)";
    ctx.font = "13px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Enroll two or more photos to see the space take shape", cx, cy);
    ctx.textAlign = "left";
    requestAnimationFrame(drawMap);
    return;
  }

  // clusters: centroid labels and soft halos
  const groups = {};
  state.points.forEach((p) => {
    const t = Math.min(1, (now - p.born) / 900);
    const e = 1 - Math.pow(1 - t, 3);
    const [tx, ty] = toXY(p);
    p.sx = cx + (tx - cx) * e + Math.sin(now / 1400 + p.seed) * 2.2;
    p.sy = cy + (ty - cy) * e + Math.cos(now / 1700 + p.seed) * 2.2;
    p.alpha = e;
    (groups[p.person_id] ||= []).push(p);
  });
  Object.values(groups).forEach((pts) => {
    const gx = pts.reduce((s, p) => s + p.sx, 0) / pts.length;
    const gy = pts.reduce((s, p) => s + p.sy, 0) / pts.length;
    const halo = ctx.createRadialGradient(gx, gy, 0, gx, gy, 60);
    halo.addColorStop(0, pts[0].color + "33");
    halo.addColorStop(1, pts[0].color + "00");
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(gx, gy, 60, 0, Math.PI * 2);
    ctx.fill();
    pts.forEach((p) => {
      ctx.strokeStyle = p.color + "40";
      ctx.beginPath();
      ctx.moveTo(gx, gy);
      ctx.lineTo(p.sx, p.sy);
      ctx.stroke();
    });
    pts.forEach((p) => {
      ctx.globalAlpha = p.alpha;
      ctx.fillStyle = p.color;
      ctx.shadowColor = p.color;
      ctx.shadowBlur = 14;
      ctx.beginPath();
      ctx.arc(p.sx, p.sy, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
    });
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#e8ecff";
    ctx.font = "600 12.5px Inter, system-ui, sans-serif";
    ctx.fillText(pts[0].name, gx + 12, gy - 12);
  });

  // the latest query flies in from the center
  const q = state.query;
  if (q) {
    const age = now - q.born;
    const t = Math.min(1, age / 800);
    const e = 1 - Math.pow(1 - t, 3);
    const [tx, ty] = toXY(q);
    const x = cx + (tx - cx) * e, y = cy + (ty - cy) * e;
    if (q.best != null && groups[q.best] && t === 1) {
      const pts = groups[q.best];
      const gx = pts.reduce((s, p) => s + p.sx, 0) / pts.length;
      const gy = pts.reduce((s, p) => s + p.sy, 0) / pts.length;
      ctx.setLineDash([4, 5]);
      ctx.strokeStyle = q.color;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(gx, gy);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    for (let k = 0; k < 3; k++) {
      const phase = ((age / 1600 + k / 3) % 1);
      ctx.strokeStyle = q.color;
      ctx.globalAlpha = 1 - phase;
      ctx.beginPath();
      ctx.arc(x, y, 6 + phase * 26, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#ffffff";
    ctx.shadowColor = q.color;
    ctx.shadowBlur = 22;
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.shadowBlur = 0;
  }
  requestAnimationFrame(drawMap);
}
requestAnimationFrame(drawMap);

// ---------------------------------------------------------------- live socket
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onopen = () => {
    $("live-dot").classList.add("on");
    $("live-label").textContent = "live";
  };
  ws.onclose = () => {
    $("live-dot").classList.remove("on");
    $("live-label").textContent = "reconnecting";
    setTimeout(connect, 1500);
  };
  ws.onmessage = async (msg) => {
    const data = JSON.parse(msg.data);
    if (data.event) pushFeed(data.event);
    if (data.type === "enroll" || data.type === "delete") {
      await refresh().catch(() => {});
      if (data.type === "enroll") pulsePerson(data.person.id);
    }
  };
}

// ---------------------------------------------------------------- wiring
document.querySelectorAll(".tab").forEach((tab) =>
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
    state.mode = tab.dataset.mode;
    $("identify-controls").hidden = state.mode !== "identify";
    $("enroll-controls").hidden = state.mode !== "enroll";
    if (state.mode === "enroll" && state.source !== "video") startCamera();
  }),
);

$("btn-camera").addEventListener("click", startCamera);
$("btn-scan").addEventListener("click", async () => {
  try {
    if (state.source === "still") {
      const blob = await fetch(still.src).then((r) => r.blob());
      return identify(blob);
    }
    identify(await frameBlob());
  } catch (err) {
    toast(err.message, true);
  }
});

function useStill(file) {
  still.src = URL.createObjectURL(file);
  showSource("still");
  if (video.srcObject) video.srcObject.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  $("btn-camera").textContent = "Start camera";
  $("btn-camera").disabled = false;
  still.onload = () => identify(file);
}

$("file-identify").addEventListener("change", (e) => e.target.files[0] && useStill(e.target.files[0]));
$("file-enroll").addEventListener("change", (e) => [...e.target.files].forEach(addShot));
$("btn-capture").addEventListener("click", async () => {
  try {
    addShot(await frameBlob());
    flash();
  } catch (err) {
    toast(err.message, true);
  }
});
$("btn-save").addEventListener("click", saveEnroll);
$("enroll-name").addEventListener("keydown", (e) => e.key === "Enter" && saveEnroll());

$("auto-scan").addEventListener("change", (e) => {
  clearInterval(state.auto);
  if (!e.target.checked) return;
  if (state.source !== "video") startCamera();
  state.auto = setInterval(async () => {
    if (state.mode !== "identify" || state.source !== "video" || state.busy) return;
    try {
      await identify(await frameBlob(), false);
    } catch {}
  }, 1400);
});

stage.addEventListener("dragover", (e) => e.preventDefault());
stage.addEventListener("drop", (e) => {
  e.preventDefault();
  const file = e.dataTransfer.files[0];
  if (!file) return;
  if (state.mode === "enroll") addShot(file);
  else useStill(file);
});

refresh().catch((err) => toast(err.message, true));
connect();
