/**
 * Unlimited-SVG Studio 프론트엔드 제어 스크립트
 * - 드래그 앤 드롭 / 클립보드 붙여넣기 / 샘플 로드
 * - 실시간 예상 VRAM 계산
 * - SSE 스트리밍 변환 진행률 표시 및 중단
 * - 슬라이더 비교 / 나란히 보기 / SVG 단독 / 코드 뷰어 + 동기화 줌/팬
 */

const state = {
  selectedFile: null,
  selectedSample: null,
  previewUrl: null,
  preset: "cad",
  resolution: 2048,
  viewMode: "slider",
  splitPercent: 50,
  zoom: 1,
  panX: 0,
  panY: 0,
  activeJobId: null,
  eventSource: null,
  currentItem: null,
  currentSvgText: "",
  filteredSvgText: "",
  filteredBlobUrl: null,
  svgRootEl: null,
  sharedNodes: [],
  layers: [], // [{ id, node, shapeCount, textCount, visible }]
  soloId: null,
  preSoloVisible: null,
  layerPanelOpen: true,
  gpuInfo: null,
};

const LAYER_COLORS = [
  "#6366f1", "#38bdf8", "#10b981", "#f59e0b",
  "#ec4899", "#a855f7", "#14b8a6", "#f97316",
];
const SHARED_SVG_TAGS = new Set(["defs", "style", "metadata", "title", "desc"]);
const SHAPE_SVG_TAGS = new Set([
  "path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "use", "image",
]);

const el = (id) => document.getElementById(id);

function showToast(message, level = "ok") {
  const container = el("toastContainer");
  const node = document.createElement("div");
  node.className = `toast ${level}`;
  node.textContent = message;
  container.appendChild(node);
  setTimeout(() => {
    node.style.opacity = "0";
    node.style.transition = "opacity 0.25s ease";
    setTimeout(() => node.remove(), 260);
  }, 3600);
}

/* 테마 전환 */
function initTheme() {
  const saved = localStorage.getItem("svg_studio_theme") || "dark";
  applyTheme(saved);
  el("btnTheme").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
    localStorage.setItem("svg_studio_theme", next);
  });
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  el("themeIconDark").classList.toggle("hidden", theme === "light");
  el("themeIconLight").classList.toggle("hidden", theme !== "light");
}

/* GPU 및 서버 상태 조회 */
async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    state.gpuInfo = data.gpu;

    const dot = el("gpuDot");
    if (data.gpu.available) {
      dot.className = "status-dot ok";
      el("gpuName").textContent = data.gpu.gpu_name;
      el("gpuVram").textContent = `여유 ${data.gpu.free_gb.toFixed(2)} / ${data.gpu.total_gb.toFixed(2)} GiB`;
      const rec = data.gpu.recommended_profile;
      el("gpuProfileBadge").textContent = rec ? `${rec.name} 추천` : "-";
    } else {
      dot.className = "status-dot err";
      el("gpuName").textContent = "CUDA GPU 없음";
      el("gpuVram").textContent = "-";
      el("gpuProfileBadge").textContent = "오프라인";
    }

    if (data.loaded_model) {
      el("modelStateText").textContent = `모델 로드됨 (${data.loaded_model.quant.toUpperCase()})`;
      el("btnUnload").disabled = Boolean(state.activeJobId);
    } else {
      el("modelStateText").textContent = data.model_ready ? "모델 대기 중" : "모델 미설치";
      el("btnUnload").disabled = true;
    }

    await updateEstimate();
  } catch (err) {
    showToast(`서버 상태를 불러오지 못했습니다: ${err.message}`, "err");
  }
}

/* 예상 VRAM 갱신 */
async function updateEstimate() {
  const payload = {
    profile: el("optProfile").value,
    quant: el("optQuant").value || null,
    sam_chunk: el("optSamChunk").value ? Number(el("optSamChunk").value) : null,
    max_new_tokens: el("optMaxTokens").value ? Number(el("optMaxTokens").value) : null,
    offload_vision: el("optOffload").checked,
    resolution: state.resolution,
  };

  try {
    const res = await fetch("/api/estimate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) return;
    const data = await res.json();
    const mem = data.memory;
    const total = state.gpuInfo?.total_gb || 6.0;
    const ratio = Math.min(100, Math.round((mem.overall_peak_gb / total) * 100));

    el("estVramText").textContent =
      `Prefill ${mem.prefill_peak_gb.toFixed(2)} / Decode ${mem.decode_peak_gb.toFixed(2)} GiB (${data.profile.name}·${data.profile.quant.toUpperCase()})`;

    const bar = el("estVramBar");
    bar.style.width = `${ratio}%`;
    bar.className = "meter-fill";
    if (ratio >= 92) bar.classList.add("danger");
    else if (ratio >= 78) bar.classList.add("warn");

    const warnBox = el("estWarnings");
    warnBox.innerHTML = "";
    for (const w of data.warnings || []) {
      const div = document.createElement("div");
      div.className = "vram-warn-item";
      div.textContent = `⚠ ${w}`;
      warnBox.appendChild(div);
    }
  } catch {
    // 네트워크 일시 오류 무시
  }
}

/* 샘플 목록 로드 */
async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    const samples = await res.json();
    const container = el("sampleChips");
    container.innerHTML = "";
    if (!samples.length) {
      container.innerHTML = '<span class="muted">samples 폴더에 이미지가 없습니다.</span>';
      return;
    }
    for (const s of samples) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-chip";
      btn.dataset.sample = s.name;
      btn.textContent = s.name;
      btn.addEventListener("click", () => selectSample(s));
      container.appendChild(btn);
    }
  } catch {
    el("sampleChips").innerHTML = '<span class="muted">샘플 목록 로드 실패</span>';
  }
}

function setInputPreview(url, name, extraText) {
  if (state.previewUrl && state.previewUrl.startsWith("blob:")) {
    URL.revokeObjectURL(state.previewUrl);
  }
  state.previewUrl = url;
  const img = el("previewImg");
  img.onload = () => {
    el("previewDim").textContent = `${img.naturalWidth}×${img.naturalHeight}${extraText ? " · " + extraText : ""}`;
  };
  img.src = url;
  el("previewName").textContent = name;
  el("dropzoneEmpty").classList.add("hidden");
  el("dropzonePreview").classList.remove("hidden");
  el("btnConvert").disabled = Boolean(state.activeJobId);
}

function selectFile(file) {
  state.selectedFile = file;
  state.selectedSample = null;
  document.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("active"));
  const url = URL.createObjectURL(file);
  const sizeKb = (file.size / 1024).toFixed(0);
  setInputPreview(url, file.name, `${sizeKb} KB`);
}

function selectSample(sample) {
  state.selectedFile = null;
  state.selectedSample = sample.name;
  document.querySelectorAll(".sample-chip").forEach((c) => {
    c.classList.toggle("active", c.dataset.sample === sample.name);
  });
  setInputPreview(sample.url, sample.name, `${sample.size_kb} KB`);
}

function clearInput() {
  state.selectedFile = null;
  state.selectedSample = null;
  el("fileInput").value = "";
  document.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("active"));
  el("dropzoneEmpty").classList.remove("hidden");
  el("dropzonePreview").classList.add("hidden");
  el("btnConvert").disabled = true;
}

/* 드래그 앤 드롭 & 붙여넣기 */
function initDropzone() {
  const dz = el("dropzone");
  const input = el("fileInput");

  dz.addEventListener("click", (e) => {
    if (e.target.id === "btnClearInput") return;
    input.click();
  });

  el("btnClearInput").addEventListener("click", (e) => {
    e.stopPropagation();
    clearInput();
  });

  input.addEventListener("change", () => {
    if (input.files && input.files[0]) {
      selectFile(input.files[0]);
    }
  });

  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) selectFile(file);
  });

  // 클립보드 이미지(Ctrl+V) 붙여넣기 지원
  window.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const blob = item.getAsFile();
        if (blob) {
          const pasted = new File([blob], `clipboard_${Date.now()}.png`, { type: blob.type });
          selectFile(pasted);
          showToast("클립보드 이미지를 불러왔습니다.", "ok");
        }
        break;
      }
    }
  });
}

/* 변환 시작 & SSE 수신 */
async function startConversion() {
  if (!state.selectedFile && !state.selectedSample) {
    showToast("먼저 변환할 이미지를 선택해 주세요.", "warn");
    return;
  }

  const form = new FormData();
  if (state.selectedFile) {
    form.append("file", state.selectedFile);
  } else {
    form.append("sample_name", state.selectedSample);
  }
  form.append("profile", el("optProfile").value);
  if (el("optQuant").value) form.append("quant", el("optQuant").value);
  if (el("optSamChunk").value) form.append("sam_chunk", el("optSamChunk").value);
  if (el("optMaxTokens").value) form.append("max_new_tokens", el("optMaxTokens").value);
  form.append("offload_vision", el("optOffload").checked ? "true" : "false");
  form.append("resolution", String(state.resolution));
  form.append("preset", state.preset);
  if (el("optTemp").value !== "") form.append("temperature", el("optTemp").value);

  setRunningUI(true);
  resetProgressBanner();

  try {
    const res = await fetch("/api/convert", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "변환 요청이 거부되었습니다.");
    }
    state.activeJobId = data.job_id;
    listenJobEvents(data.job_id);
  } catch (err) {
    setRunningUI(false);
    el("progressBanner").classList.add("hidden");
    showToast(err.message, "err");
  }
}

function setRunningUI(running) {
  el("btnConvert").classList.toggle("hidden", running);
  el("btnCancel").classList.toggle("hidden", !running);
  el("btnUnload").disabled = running;
  if (!running) {
    el("btnConvert").disabled = !(state.selectedFile || state.selectedSample);
  }
}

function resetProgressBanner() {
  el("progressBanner").classList.remove("hidden");
  el("progTokens").textContent = "0 토큰";
  el("progSpeed").textContent = "0.0 tok/s";
  el("progElapsed").textContent = "0.0초";
  el("progMessage").textContent = "작업을 시작하는 중...";
  el("liveCodeTail").textContent = "";
  el("liveCodeTail").classList.add("hidden");
  setActiveStep("preprocess");
}

function setActiveStep(stage) {
  const order = ["preprocess", "loading", "prefill", "generating"];
  const mapped = stage === "loaded" ? "loading" : stage;
  const idx = order.indexOf(mapped);
  document.querySelectorAll(".step-pill").forEach((pill) => {
    const pIdx = order.indexOf(pill.dataset.step);
    pill.classList.remove("active", "done");
    if (idx === -1) return;
    if (pIdx < idx) pill.classList.add("done");
    else if (pIdx === idx) pill.classList.add("active");
  });
}

function listenJobEvents(jobId) {
  if (state.eventSource) {
    state.eventSource.close();
  }
  const es = new EventSource(`/api/jobs/${jobId}/events`);
  state.eventSource = es;

  es.onmessage = async (e) => {
    const ev = JSON.parse(e.data);
    if (ev.message) {
      el("progMessage").textContent = ev.message;
    }
    if (ev.stage && ev.stage !== "complete") {
      setActiveStep(ev.stage);
    }
    if (typeof ev.tokens === "number") {
      el("progTokens").textContent = `${ev.tokens.toLocaleString()} 토큰`;
    }
    if (typeof ev.tokens_per_sec === "number") {
      el("progSpeed").textContent = `${ev.tokens_per_sec.toFixed(1)} tok/s`;
    }
    if (typeof ev.elapsed === "number") {
      el("progElapsed").textContent = `${ev.elapsed.toFixed(1)}초`;
    }
    if (ev.preview_tail) {
      const pre = el("liveCodeTail");
      pre.classList.remove("hidden");
      pre.textContent = ev.preview_tail;
      pre.scrollTop = pre.scrollHeight;
    }

    if (ev.stage === "complete") {
      es.close();
      state.eventSource = null;
      state.activeJobId = null;
      setRunningUI(false);
      el("progressBanner").classList.add("hidden");

      if (ev.status === "ok") {
        showToast(ev.message || "SVG 변환이 완료되었습니다.", "ok");
      } else if (ev.status === "cancelled") {
        showToast("변환이 중단되었습니다. 부분 출력이 저장되었습니다.", "warn");
      } else {
        showToast(ev.message || `변환 상태: ${ev.status}`, "err");
      }

      await refreshStatus();
      await loadHistory(ev.out_id);
    }
  };

  es.onerror = () => {
    es.close();
    state.eventSource = null;
    if (state.activeJobId) {
      state.activeJobId = null;
      setRunningUI(false);
      showToast("실시간 상태 연결이 끊어졌습니다. 히스토리를 새로고침해 확인하세요.", "warn");
    }
  };
}

async function cancelConversion() {
  if (!state.activeJobId) return;
  try {
    await fetch(`/api/jobs/${state.activeJobId}/cancel`, { method: "POST" });
    showToast("중단을 요청했습니다. 잠시만 기다려 주세요.", "warn");
  } catch (err) {
    showToast(`중단 요청 실패: ${err.message}`, "err");
  }
}

async function unloadModel() {
  try {
    const res = await fetch("/api/model/unload", { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "언로드 실패");
    showToast(data.message, "ok");
    await refreshStatus();
  } catch (err) {
    showToast(err.message, "err");
  }
}

/* 히스토리 로드 & 선택 결과 렌더링 */
async function loadHistory(selectId = null) {
  try {
    const res = await fetch("/api/history");
    const items = await res.json();
    const list = el("historyList");
    list.innerHTML = "";

    if (!items.length) {
      list.innerHTML = '<span class="muted">아직 변환된 기록이 없습니다. 좌측에서 이미지를 변환해 보세요.</span>';
      return;
    }

    for (const item of items) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "history-card";
      btn.dataset.id = item.id;

      const thumbSrc = item.svg_url || item.input_url || "";
      const m = item.meta || {};
      const badgeCls = item.status === "ok" ? "badge-ok" : item.status === "cancelled" ? "badge-warn" : "badge-err";

      btn.innerHTML = `
        <img class="history-thumb" src="${thumbSrc}" alt="" loading="lazy" />
        <div class="history-info">
          <div class="history-name" title="${item.id}">${item.name}</div>
          <div class="history-sub">${(m.quant || "-").toUpperCase()} · ${m.resolution || "-"}px · ${m.tokens_per_sec || 0} t/s</div>
          <div><span class="badge ${badgeCls}">${item.status}</span></div>
        </div>
      `;
      btn.addEventListener("click", () => selectHistoryItem(item));
      list.appendChild(btn);
    }

    // 지정된 ID 또는 첫 번째 성공 항목을 자동 선택
    const target =
      (selectId && items.find((i) => i.id === selectId)) ||
      (!state.currentItem && (items.find((i) => i.status === "ok") || items[0])) ||
      (state.currentItem && items.find((i) => i.id === state.currentItem.id));

    if (target) {
      await selectHistoryItem(target);
    }
  } catch (err) {
    showToast(`히스토리 로드 실패: ${err.message}`, "err");
  }
}

async function selectHistoryItem(item) {
  state.currentItem = item;
  state.currentSvgText = "";

  document.querySelectorAll(".history-card").forEach((c) => {
    c.classList.toggle("active", c.dataset.id === item.id);
  });

  const inputUrl = item.input_url || "";
  const svgUrl = item.svg_url || "";

  el("sliderInputImg").src = inputUrl;
  el("sideInputImg").src = inputUrl;

  if (svgUrl) {
    el("sliderSvgImg").src = svgUrl;
    el("sideSvgImg").src = svgUrl;
    el("soloSvgImg").src = svgUrl;
    try {
      const res = await fetch(svgUrl);
      state.currentSvgText = await res.text();
    } catch {
      state.currentSvgText = "";
    }
  } else {
    el("sliderSvgImg").removeAttribute("src");
    el("sideSvgImg").removeAttribute("src");
    el("soloSvgImg").removeAttribute("src");
    if (item.raw_url) {
      try {
        const res = await fetch(item.raw_url);
        state.currentSvgText = await res.text();
      } catch {
        state.currentSvgText = "";
      }
    }
  }

  // 코드 뷰 업데이트 & 레이어 파싱
  if (item.has_svg && state.currentSvgText) {
    parseAndInitLayers(state.currentSvgText);
  } else {
    clearLayersState();
    updateCodeView(state.currentSvgText);
  }

  const compareLink = el("linkOpenCompare");
  if (item.compare_url) {
    compareLink.href = item.compare_url;
    compareLink.classList.remove("hidden");
  } else {
    compareLink.classList.add("hidden");
  }

  el("btnCopyCode").disabled = !state.currentSvgText;
  el("btnDownloadSvg").disabled = !item.has_svg;

  // 메트릭 바 표시
  el("metricName").textContent = `${item.name} (${item.id})`;
  const badge = el("metricStatusBadge");
  badge.classList.remove("hidden", "badge-ok", "badge-warn", "badge-err");
  badge.textContent = item.status;
  badge.classList.add(item.status === "ok" ? "badge-ok" : item.status === "cancelled" ? "badge-warn" : "badge-err");

  const m = item.meta || {};
  const chips = [
    `${m.profile || "-"} · ${(m.quant || "-").toUpperCase()}`,
    `${m.resolution || "-"}px`,
    `${(m.new_tokens || 0).toLocaleString()} 토큰`,
    `${m.seconds || 0}초 (${m.tokens_per_sec || 0} tok/s)`,
    `VRAM ${m.peak_alloc_gb || 0} / ${m.peak_reserved_gb || 0} GiB`,
  ];
  el("metricsChips").innerHTML = chips.map((c) => `<span class="metric-chip">${c}</span>`).join("");

  resetZoom();
  renderViewMode();
}

/* 뷰 모드 & 줌/팬 & 슬라이더 커튼 */
function renderViewMode() {
  const hasItem = Boolean(state.currentItem);
  el("emptyStage").classList.toggle("hidden", hasItem);
  el("viewSlider").classList.toggle("hidden", !hasItem || state.viewMode !== "slider");
  el("viewSide").classList.toggle("hidden", !hasItem || state.viewMode !== "side");
  el("viewSvg").classList.toggle("hidden", !hasItem || state.viewMode !== "svg");
  el("viewCode").classList.toggle("hidden", !hasItem || state.viewMode !== "code");
  el("canvasControls").classList.toggle("hidden", state.viewMode === "code");
}

function applyTransform() {
  const t = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
  el("sliderPanZoom").style.transform = t;
  el("soloPanZoom").style.transform = t;
  el("sideInputImg").style.transform = t;
  el("sideSvgImg").style.transform = t;
  el("zoomLabel").textContent = `${Math.round(state.zoom * 100)}%`;
}

function resetZoom() {
  state.zoom = 1;
  state.panX = 0;
  state.panY = 0;
  applyTransform();
}

function setSplit(percent) {
  state.splitPercent = Math.max(0, Math.min(100, percent));
  // 왼쪽은 원본만, 오른쪽은 SVG만 표시하여 투명 배경 SVG에서도 절대 겹치지 않도록 양방향 클립
  el("sliderInputOverlay").style.clipPath = `inset(0 ${100 - state.splitPercent}% 0 0)`;
  el("sliderSvgOverlay").style.clipPath = `inset(0 0 0 ${state.splitPercent}%)`;
  el("splitDivider").style.left = `${state.splitPercent}%`;
}

function initViewerInteractions() {
  // 뷰 탭 전환
  el("viewModeTabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.viewMode = btn.dataset.mode;
    el("viewModeTabs").querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b === btn);
    });
    renderViewMode();
  });

  // 줌 버튼
  el("btnZoomIn").addEventListener("click", () => {
    state.zoom = Math.min(8, state.zoom * 1.25);
    applyTransform();
  });
  el("btnZoomOut").addEventListener("click", () => {
    state.zoom = Math.max(0.25, state.zoom / 1.25);
    applyTransform();
  });
  el("btnZoomReset").addEventListener("click", resetZoom);

  // 배경 토글
  el("bgControls").addEventListener("click", (e) => {
    const dot = e.target.closest(".bg-dot");
    if (!dot) return;
    el("bgControls").querySelectorAll(".bg-dot").forEach((d) => d.classList.toggle("active", d === dot));
    const vp = el("canvasViewport");
    vp.classList.remove("bg-checker", "bg-white", "bg-dark");
    vp.classList.add(`bg-${dot.dataset.bg}`);
  });

  // 마우스 휠 확대/축소
  const vp = el("canvasViewport");
  vp.addEventListener("wheel", (e) => {
    if (state.viewMode === "code" || !state.currentItem) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.14 : 1 / 1.14;
    state.zoom = Math.max(0.25, Math.min(8, state.zoom * factor));
    applyTransform();
  }, { passive: false });

  // 슬라이더 드래그
  let draggingSplit = false;
  const divider = el("splitDivider");
  const frame = el("compareFrame");

  divider.addEventListener("pointerdown", (e) => {
    e.stopPropagation();
    draggingSplit = true;
    divider.setPointerCapture(e.pointerId);
  });

  divider.addEventListener("pointermove", (e) => {
    if (!draggingSplit) return;
    const rect = frame.getBoundingClientRect();
    const pct = ((e.clientX - rect.left) / rect.width) * 100;
    setSplit(pct);
  });

  divider.addEventListener("pointerup", (e) => {
    draggingSplit = false;
    divider.releasePointerCapture(e.pointerId);
  });

  // 캔버스 드래그 패닝
  let panning = false;
  let startX = 0;
  let startY = 0;
  let origX = 0;
  let origY = 0;

  vp.addEventListener("pointerdown", (e) => {
    if (draggingSplit || state.viewMode === "code" || !state.currentItem) return;
    if (e.target.closest("#splitDivider")) return;
    panning = true;
    startX = e.clientX;
    startY = e.clientY;
    origX = state.panX;
    origY = state.panY;
    el("viewSlider").classList.add("panning");
    el("viewSvg").classList.add("panning");
  });

  window.addEventListener("pointermove", (e) => {
    if (!panning) return;
    state.panX = origX + (e.clientX - startX);
    state.panY = origY + (e.clientY - startY);
    applyTransform();
  });

  window.addEventListener("pointerup", () => {
    if (!panning) return;
    panning = false;
    el("viewSlider").classList.remove("panning");
    el("viewSvg").classList.remove("panning");
  });

  // 코드 복사 & SVG 다운로드 (현재 켜진 레이어 기준)
  el("btnCopyCode").addEventListener("click", async () => {
    const text = state.filteredSvgText || state.currentSvgText;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      showToast("현재 표시 중인 SVG 코드를 클립보드에 복사했습니다.", "ok");
    } catch {
      showToast("클립보드 복사에 실패했습니다.", "err");
    }
  });

  el("btnDownloadSvg").addEventListener("click", () => {
    const text = state.filteredSvgText || state.currentSvgText;
    if (!state.currentItem?.has_svg || !text) return;
    const stem = state.currentItem.name.replace(/\.[^.]+$/, "");
    const visibleIds = getVisibleLayerIds();
    const allOn = visibleIds.length === state.layers.length;
    const suffix = allOn ? "" : visibleIds.length === 1 ? `__${visibleIds[0]}` : `__selected_${visibleIds.length}layers`;
    downloadBlob(new Blob([text], { type: "image/svg+xml;charset=utf-8" }), `${stem}${suffix}.svg`);
  });
}

/* ================= 레이어 분석 · 실시간 토글 · 분리 내보내기 ================= */

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1200);
}

function updateCodeView(svgText) {
  el("svgCodeContent").textContent = svgText || "(표시할 SVG 코드가 없습니다)";
  const lines = svgText ? svgText.split("\n").length : 0;
  const kb = (new Blob([svgText || ""]).size / 1024).toFixed(1);
  el("codeStats").textContent = `${lines.toLocaleString()}줄 · ${kb} KB`;
}

function clearLayersState() {
  if (state.filteredBlobUrl) {
    URL.revokeObjectURL(state.filteredBlobUrl);
    state.filteredBlobUrl = null;
  }
  state.svgRootEl = null;
  state.sharedNodes = [];
  state.layers = [];
  state.soloId = null;
  state.preSoloVisible = null;
  state.filteredSvgText = state.currentSvgText;
  renderLayerPanel();
}

function parseAndInitLayers(svgText) {
  clearLayersState();
  const parser = new DOMParser();
  const doc = parser.parseFromString(svgText, "image/svg+xml");
  const root = doc.documentElement;
  if (!root || root.localName !== "svg" || doc.querySelector("parsererror")) {
    state.filteredSvgText = svgText;
    updateCodeView(svgText);
    renderLayerPanel();
    return;
  }

  state.svgRootEl = root;
  const shared = [];
  const layers = [];
  const usedIds = new Set();

  for (const child of Array.from(root.children)) {
    const tag = (child.localName || child.tagName || "").toLowerCase();
    if (SHARED_SVG_TAGS.has(tag)) {
      shared.push(child);
      continue;
    }

    let rawId = (child.getAttribute("id") || "").trim();
    if (!rawId) rawId = `layer-${layers.length + 1}`;
    let layerId = rawId;
    let suffix = 2;
    while (usedIds.has(layerId)) {
      layerId = `${rawId}-${suffix}`;
      suffix += 1;
    }
    usedIds.add(layerId);

    // 하위 도형/텍스트 개수 집계
    let shapeCount = SHAPE_SVG_TAGS.has(tag) ? 1 : 0;
    let textCount = tag === "text" ? 1 : 0;
    child.querySelectorAll("*").forEach((desc) => {
      const dt = (desc.localName || desc.tagName || "").toLowerCase();
      if (SHAPE_SVG_TAGS.has(dt)) shapeCount += 1;
      if (dt === "text") textCount += 1;
    });

    layers.push({
      id: layerId,
      tag,
      node: child,
      shapeCount,
      textCount,
      visible: true,
    });
  }

  state.sharedNodes = shared;
  state.layers = layers;
  state.filteredSvgText = svgText;
  updateCodeView(svgText);
  renderLayerPanel();
}

function getVisibleLayerIds() {
  return state.layers.filter((l) => l.visible).map((l) => l.id);
}

function buildClientFilteredSvg(includedIdSet) {
  if (!state.svgRootEl) return state.currentSvgText;
  const clone = state.svgRootEl.cloneNode(false);
  for (const sNode of state.sharedNodes) {
    clone.appendChild(sNode.cloneNode(true));
  }
  for (const layer of state.layers) {
    if (includedIdSet.has(layer.id)) {
      clone.appendChild(layer.node.cloneNode(true));
    }
  }
  return new XMLSerializer().serializeToString(clone);
}

function applyLayerFilterToViewer() {
  if (!state.currentItem?.has_svg || !state.layers.length) return;
  const visibleIds = getVisibleLayerIds();
  const allOn = visibleIds.length === state.layers.length;

  if (state.filteredBlobUrl) {
    URL.revokeObjectURL(state.filteredBlobUrl);
    state.filteredBlobUrl = null;
  }

  let displayUrl = state.currentItem.svg_url;
  if (allOn) {
    state.filteredSvgText = state.currentSvgText;
  } else {
    state.filteredSvgText = buildClientFilteredSvg(new Set(visibleIds));
    const blob = new Blob([state.filteredSvgText], { type: "image/svg+xml;charset=utf-8" });
    state.filteredBlobUrl = URL.createObjectURL(blob);
    displayUrl = state.filteredBlobUrl;
  }

  el("sliderSvgImg").src = displayUrl;
  el("sideSvgImg").src = displayUrl;
  el("soloSvgImg").src = displayUrl;
  updateCodeView(state.filteredSvgText);
  renderLayerPanel();
}

function toggleLayerVisibility(layerId) {
  const target = state.layers.find((l) => l.id === layerId);
  if (!target) return;
  target.visible = !target.visible;
  state.soloId = null;
  state.preSoloVisible = null;
  applyLayerFilterToViewer();
}

function toggleLayerSolo(layerId) {
  if (state.soloId === layerId) {
    // 단독 보기 해제 → 이전 가시성 복구
    const restore = state.preSoloVisible;
    state.layers.forEach((l) => {
      l.visible = restore ? restore.has(l.id) : true;
    });
    state.soloId = null;
    state.preSoloVisible = null;
  } else {
    if (!state.soloId) {
      state.preSoloVisible = new Set(getVisibleLayerIds());
    }
    state.soloId = layerId;
    state.layers.forEach((l) => {
      l.visible = l.id === layerId;
    });
  }
  applyLayerFilterToViewer();
}

function renderLayerPanel() {
  const list = el("layerList");
  const total = state.layers.length;
  const visibleCount = getVisibleLayerIds().length;

  el("layerCountBadge").textContent = String(total);
  el("layerVisibleSummary").textContent = `${visibleCount} / ${total}`;

  const hasLayers = total > 0;
  el("btnLayersAll").disabled = !hasLayers;
  el("btnLayersNone").disabled = !hasLayers;
  el("btnLayersInvert").disabled = !hasLayers;
  el("btnExportSelectedSvg").disabled = !hasLayers || visibleCount === 0;
  el("btnExportLayersZip").disabled = !hasLayers || visibleCount === 0;
  el("btnSaveLayersLocal").disabled = !hasLayers || visibleCount === 0;

  if (!hasLayers) {
    list.innerHTML = '<div class="layer-empty">SVG 결과를 선택하면 레이어 목록이 표시됩니다.</div>';
    return;
  }

  const eyeOpenSvg =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>';
  const eyeOffSvg =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19"/><line x1="1" y1="1" x2="23" y2="23"/></svg>';
  const dlSvg =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>';

  list.innerHTML = "";
  state.layers.forEach((layer, idx) => {
    const color = LAYER_COLORS[idx % LAYER_COLORS.length];
    const row = document.createElement("div");
    row.className = "layer-item";
    if (!layer.visible) row.classList.add("muted-layer");
    if (state.soloId === layer.id) row.classList.add("solo-layer");

    const statsParts = [];
    if (layer.shapeCount > 0) statsParts.push(`도형 ${layer.shapeCount}`);
    if (layer.textCount > 0) statsParts.push(`텍스트 ${layer.textCount}`);
    if (!statsParts.length) statsParts.push(`<${layer.tag}>`);

    row.innerHTML = `
      <span class="layer-color-dot" style="background:${color}"></span>
      <button type="button" class="layer-eye-btn" title="레이어 표시/숨김">${layer.visible ? eyeOpenSvg : eyeOffSvg}</button>
      <div class="layer-meta" title="${layer.id} (클릭하여 표시 전환)">
        <span class="layer-id">${layer.id}</span>
        <span class="layer-counts">${statsParts.join(" · ")}</span>
      </div>
      <div class="layer-actions">
        <button type="button" class="layer-solo-btn ${state.soloId === layer.id ? "active" : ""}" title="이 레이어만 단독 보기 (다시 클릭 시 복구)">S</button>
        <button type="button" class="layer-dl-btn" title="이 레이어만 개별 SVG로 다운로드">${dlSvg}</button>
      </div>
    `;

    row.querySelector(".layer-eye-btn").addEventListener("click", () => toggleLayerVisibility(layer.id));
    row.querySelector(".layer-meta").addEventListener("click", () => toggleLayerVisibility(layer.id));
    row.querySelector(".layer-solo-btn").addEventListener("click", () => toggleLayerSolo(layer.id));
    row.querySelector(".layer-dl-btn").addEventListener("click", () => exportLayersFromServer([layer.id], "svg"));

    list.appendChild(row);
  });
}

async function exportLayersFromServer(layerIds, mode) {
  if (!state.currentItem) return;
  const stem = state.currentItem.name.replace(/\.[^.]+$/, "");
  const endpoint =
    mode === "zip"
      ? "/api/layers/export-zip"
      : mode === "local"
      ? "/api/layers/save-local"
      : "/api/layers/export-svg";

  try {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        item_id: state.currentItem.id,
        layer_ids: layerIds,
        filename_prefix: stem,
      }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "레이어 내보내기에 실패했습니다.");
    }

    if (mode === "local") {
      const data = await res.json();
      showToast(`${data.count}개 레이어를 저장했습니다: ${data.saved_dir}`, "ok");
      return;
    }

    const blob = await res.blob();
    if (mode === "zip") {
      downloadBlob(blob, `${stem}_layers.zip`);
      showToast(`${layerIds.length}개 개별 레이어 ZIP을 다운로드했습니다.`, "ok");
    } else {
      const suffix = layerIds.length === 1 ? layerIds[0] : `selected_${layerIds.length}layers`;
      downloadBlob(blob, `${stem}__${suffix}.svg`);
      showToast(`레이어 SVG를 다운로드했습니다 (${suffix}).`, "ok");
    }
  } catch (err) {
    showToast(err.message, "err");
  }
}

function initLayerControls() {
  el("btnToggleLayers").addEventListener("click", () => {
    state.layerPanelOpen = !state.layerPanelOpen;
    el("layerPanel").classList.toggle("hidden", !state.layerPanelOpen);
    el("btnToggleLayers").classList.toggle("active-toggle", state.layerPanelOpen);
  });

  el("btnLayersAll").addEventListener("click", () => {
    state.soloId = null;
    state.preSoloVisible = null;
    state.layers.forEach((l) => { l.visible = true; });
    applyLayerFilterToViewer();
  });

  el("btnLayersNone").addEventListener("click", () => {
    state.soloId = null;
    state.preSoloVisible = null;
    state.layers.forEach((l) => { l.visible = false; });
    applyLayerFilterToViewer();
  });

  el("btnLayersInvert").addEventListener("click", () => {
    state.soloId = null;
    state.preSoloVisible = null;
    state.layers.forEach((l) => { l.visible = !l.visible; });
    applyLayerFilterToViewer();
  });

  el("btnExportSelectedSvg").addEventListener("click", () => {
    const ids = getVisibleLayerIds();
    if (ids.length) exportLayersFromServer(ids, "svg");
  });

  el("btnExportLayersZip").addEventListener("click", () => {
    const ids = getVisibleLayerIds();
    if (ids.length) exportLayersFromServer(ids, "zip");
  });

  el("btnSaveLayersLocal").addEventListener("click", () => {
    const ids = getVisibleLayerIds();
    if (ids.length) exportLayersFromServer(ids, "local");
  });
}

/* 컨트롤 이벤트 바인딩 */
function initControls() {
  // 프리셋 버튼
  el("presetGrid").addEventListener("click", (e) => {
    const btn = e.target.closest(".preset-btn");
    if (!btn) return;
    state.preset = btn.dataset.preset;
    el("presetGrid").querySelectorAll(".preset-btn").forEach((b) => {
      b.classList.toggle("active", b === btn);
    });
  });

  // 해상도 세그먼트
  el("resSegment").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.resolution = Number(btn.dataset.res);
    el("resSegment").querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b === btn);
    });
    updateEstimate();
  });

  // 고급 옵션 변경 시 예상 VRAM 즉시 갱신
  ["optProfile", "optQuant", "optSamChunk", "optMaxTokens", "optOffload"].forEach((id) => {
    el(id).addEventListener("change", updateEstimate);
  });

  el("btnConvert").addEventListener("click", startConversion);
  el("btnCancel").addEventListener("click", cancelConversion);
  el("btnUnload").addEventListener("click", unloadModel);
  el("btnRefreshHistory").addEventListener("click", () => loadHistory());
}

/* 초기화 */
async function bootstrap() {
  initTheme();
  initDropzone();
  initControls();
  initViewerInteractions();
  initLayerControls();
  setSplit(50);

  await Promise.all([refreshStatus(), loadSamples(), loadHistory()]);
}

bootstrap();
