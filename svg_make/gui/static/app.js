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
  roiMode: false,
  roiBox: null, // [rx, ry, rw, rh] normalized 0~1
  engine: "vtracer",
  tracePreset: "cad_color",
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
  focusIds: new Set(),
  pptStyle: "original", // original | lineart | monochrome | blueprint
  exportNoBg: false,
  softShadow: false,
  detailOpacity: 55,
  defaultDetailOpacity: 55,
  outerScale: 100,
  textItems: [], // [{ idx, layerId, origText, currentText }]
  textEditTimer: null,
  layerPanelOpen: true,
  gpuInfo: null,
  jobStartedAt: null,
  elapsedTimer: null,
};

function formatDuration(seconds, compact = false) {
  const num = Number(seconds);
  if (seconds === null || seconds === undefined || !Number.isFinite(num) || num < 0) {
    return "-";
  }
  const rounded = compact && num >= 59.5 ? Math.round(num) : Math.round(num * 10) / 10;
  if (rounded < 60) {
    return `${rounded.toFixed(1)}초`;
  }
  const hours = Math.floor(rounded / 3600);
  const mins = Math.floor((rounded % 3600) / 60);
  const rem = rounded % 60;
  if (hours > 0) {
    return `${hours}시간 ${mins}분 ${Math.round(rem)}초`;
  }
  return compact ? `${mins}분 ${Math.round(rem)}초` : `${mins}분 ${rem.toFixed(1)}초`;
}

function startElapsedTimer() {
  stopElapsedTimer();
  state.jobStartedAt = performance.now();
  el("progElapsed").textContent = "소요 0.0초";
  state.elapsedTimer = setInterval(() => {
    if (state.jobStartedAt === null) return;
    const sec = (performance.now() - state.jobStartedAt) / 1000;
    el("progElapsed").textContent = `소요 ${formatDuration(sec)}`;
  }, 500);
}

function stopElapsedTimer() {
  if (state.elapsedTimer !== null) {
    clearInterval(state.elapsedTimer);
    state.elapsedTimer = null;
  }
  state.jobStartedAt = null;
}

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

const ENGINE_GUIDES = {
  vtracer: {
    title: "정밀 트레이싱 (VTracer)",
    badge: "0.5~3초 · GPU 불필요",
    bullets: [
      "CAD 도면은 물론 실제 장비/부품 사진(<strong>PPT 제품 일러스트 · 기술 도식</strong>)의 형상·로고·글자를 <strong>왜곡·오타 없이</strong> 벡터화합니다.",
      "AutoCAD 색상별 자동 레이어 분리 및 사진 노이즈 제거(경계 보존 스무딩·특허/매뉴얼 선화)를 지원합니다.",
      '<span class="guide-tip">글자는 윤곽 <code>&lt;path&gt;</code>로 생성됩니다. 부품별 의미 레이어·편집 가능한 <code>&lt;text&gt;</code>가 필요하면 <strong>AI 시맨틱</strong>을 선택하세요.</span>',
    ],
  },
  ai: {
    title: "AI 시맨틱 (Unlimited-SVG)",
    badge: "GPU 추론 · 구조화/편집용",
    bullets: [
      "AI가 이미지를 해석해 <code>&lt;rect&gt;</code>·편집 가능한 <code>&lt;text&gt;</code>·부품별 의미 레이어로 재구성해 PPT 핵심 부품 강조(★)에 유리합니다.",
      "복잡한 장비 사진에서 세부가 단순화되면 좌측 <strong>영역 크롭(ROI)</strong>으로 핵심 부품만 확대 입력해 정밀도를 높이세요.",
      '<span class="guide-tip">AI가 만든 텍스트 오타는 우측 <strong>텍스트 오타 수정</strong>에서 즉시 고치고, <strong>PPT 호환 SVG</strong>로 저장할 수 있습니다.</span>',
    ],
  },
};

function applyEngineUI(engine) {
  state.engine = engine;
  const isVtracer = engine === "vtracer";

  el("engineSegment").querySelectorAll(".seg-btn").forEach((b) => {
    const active = b.dataset.engine === engine;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", active ? "true" : "false");
  });

  const info = ENGINE_GUIDES[engine] || ENGINE_GUIDES.vtracer;
  el("engineGuideTitle").textContent = info.title;
  el("engineGuideBadge").textContent = info.badge;
  el("engineGuideList").innerHTML = info.bullets.map((html) => `<li>${html}</li>`).join("");

  el("tracePresetGroup").classList.toggle("hidden", !isVtracer);
  el("aiPresetGroup").classList.toggle("hidden", isVtracer);
  el("vtracerAdvanced").classList.toggle("hidden", !isVtracer);
  el("aiAdvanced").classList.toggle("hidden", isVtracer);
  el("vramMeterBox").classList.toggle("hidden", isVtracer);
  el("advancedTitle").textContent = isVtracer
    ? "3. 고급 트레이싱 설정"
    : "3. 고급 GPU · 생성 설정";

  if (!isVtracer) {
    updateEstimate();
  }
  updateAiPhotoWarning();
}

function isLikelyPhotoFilename(name) {
  if (!name) return false;
  return /\.(jpe?g|webp)$/i.test(name.trim());
}

function updateAiPhotoWarning() {
  const box = el("aiPhotoWarn");
  if (!box) return;
  const inputName = state.selectedFile?.name || state.selectedSample || "";
  const tempOverride = el("optTemp")?.value;
  const effZeroTemp =
    tempOverride !== "" ? Number(tempOverride) <= 0 : state.preset !== "photo";
  const show = state.engine === "ai" && effZeroTemp && isLikelyPhotoFilename(inputName);
  box.classList.toggle("hidden", !show);
}

function syncHybridControlsUI() {
  const on = Boolean(el("optHybridGuide")?.checked);
  const subInput = el("optHybridStripText");
  const subRow = el("rowHybridStripText");
  if (subInput) subInput.disabled = !on;
  if (subRow) subRow.classList.toggle("disabled-row", !on);
}

function selectAiPreset(presetName) {
  state.preset = presetName;
  el("presetGrid").querySelectorAll(".preset-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.preset === presetName);
  });
  if (presetName === "photo") {
    el("optEnhanceLines").checked = false;
  }
  updateAiPhotoWarning();
}

function selectTracePreset(presetName) {
  state.tracePreset = presetName;
  el("tracePresetGrid").querySelectorAll(".preset-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tracePreset === presetName);
  });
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
    offload_vision: el("optOffload").value === "" ? null : el("optOffload").value === "true",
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
  resetRoiState();
  state.previewUrl = url;
  const img = el("previewImg");
  img.onload = () => {
    el("previewDim").textContent = `${img.naturalWidth}×${img.naturalHeight}${extraText ? " · " + extraText : ""}`;
    renderRoiOverlay();
  };
  img.src = url;
  el("previewName").textContent = name;
  el("dropzoneEmpty").classList.add("hidden");
  el("dropzonePreview").classList.remove("hidden");
  el("btnConvert").disabled = Boolean(state.activeJobId);
  updateAiPhotoWarning();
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
  resetRoiState();
  el("fileInput").value = "";
  document.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("active"));
  el("dropzoneEmpty").classList.remove("hidden");
  el("dropzonePreview").classList.add("hidden");
  el("btnConvert").disabled = true;
  updateAiPhotoWarning();
}

/* ================= ROI 영역 드래그 크롭 ================= */

function getContainedImageRect(img) {
  const rect = img.getBoundingClientRect();
  const nw = img.naturalWidth || rect.width;
  const nh = img.naturalHeight || rect.height;
  if (!nw || !nh || !rect.width || !rect.height) {
    return { left: rect.left, top: rect.top, width: rect.width, height: rect.height };
  }
  const scale = Math.min(rect.width / nw, rect.height / nh);
  const renderedW = nw * scale;
  const renderedH = nh * scale;
  return {
    left: rect.left + (rect.width - renderedW) / 2,
    top: rect.top + (rect.height - renderedH) / 2,
    width: renderedW,
    height: renderedH,
  };
}

function setRoiMode(enabled) {
  state.roiMode = Boolean(enabled);
  el("previewStage").classList.toggle("roi-active", state.roiMode);
  el("btnToggleRoi").classList.toggle("roi-on", state.roiMode);
  el("btnToggleRoi").textContent = state.roiMode ? "크롭 중..." : "영역 크롭";
}

function resetRoiState() {
  state.roiBox = null;
  setRoiMode(false);
  renderRoiOverlay();
}

function renderRoiOverlay(tempBox = null) {
  const box = tempBox || state.roiBox;
  const roiEl = el("roiBox");
  const badgeEl = el("roiBadge");
  const resetBtn = el("btnResetRoi");

  if (!box) {
    roiEl.classList.add("hidden");
    badgeEl.classList.add("hidden");
    resetBtn.classList.add("hidden");
    return;
  }

  const stageRect = el("previewStage").getBoundingClientRect();
  const imgRect = getContainedImageRect(el("previewImg"));
  if (!imgRect.width || !imgRect.height) return;

  const [rx, ry, rw, rh] = box;
  const left = (imgRect.left - stageRect.left) + rx * imgRect.width;
  const top = (imgRect.top - stageRect.top) + ry * imgRect.height;
  const width = rw * imgRect.width;
  const height = rh * imgRect.height;

  roiEl.style.left = `${left}px`;
  roiEl.style.top = `${top}px`;
  roiEl.style.width = `${width}px`;
  roiEl.style.height = `${height}px`;
  roiEl.classList.remove("hidden");

  badgeEl.textContent = `크롭 ${Math.round(rw * 100)}%×${Math.round(rh * 100)}%`;
  badgeEl.classList.remove("hidden");
  resetBtn.classList.toggle("hidden", !state.roiBox);
}

/* 드래그 앤 드롭 & 붙여넣기 & ROI 드래그 */
function initDropzone() {
  const dz = el("dropzone");
  const input = el("fileInput");
  const stage = el("previewStage");

  dz.addEventListener("click", (e) => {
    if (e.target.closest("#btnClearInput, #btnToggleRoi, #btnResetRoi")) return;
    if (state.roiMode && e.target.closest("#previewStage")) return;
    if (e.target.closest(".preview-bar")) return;
    input.click();
  });

  el("btnClearInput").addEventListener("click", (e) => {
    e.stopPropagation();
    clearInput();
  });

  el("btnToggleRoi").addEventListener("click", (e) => {
    e.stopPropagation();
    setRoiMode(!state.roiMode);
    if (state.roiMode) {
      showToast("미리보기 이미지 위를 드래그해 핵심 부품 영역을 지정하세요.", "ok");
    }
  });

  el("btnResetRoi").addEventListener("click", (e) => {
    e.stopPropagation();
    resetRoiState();
    showToast("크롭 영역을 초기화했습니다.", "ok");
  });

  let roiDragging = false;
  let roiStartNorm = null;
  let roiLiveBox = null;

  stage.addEventListener("pointerdown", (e) => {
    if (!state.roiMode) return;
    e.preventDefault();
    e.stopPropagation();
    const imgRect = getContainedImageRect(el("previewImg"));
    if (!imgRect.width || !imgRect.height) return;
    const nx = Math.max(0, Math.min(1, (e.clientX - imgRect.left) / imgRect.width));
    const ny = Math.max(0, Math.min(1, (e.clientY - imgRect.top) / imgRect.height));
    roiDragging = true;
    roiStartNorm = [nx, ny];
    roiLiveBox = [nx, ny, 0, 0];
    stage.setPointerCapture(e.pointerId);
  });

  stage.addEventListener("pointermove", (e) => {
    if (!roiDragging || !roiStartNorm) return;
    const imgRect = getContainedImageRect(el("previewImg"));
    if (!imgRect.width || !imgRect.height) return;
    const nx = Math.max(0, Math.min(1, (e.clientX - imgRect.left) / imgRect.width));
    const ny = Math.max(0, Math.min(1, (e.clientY - imgRect.top) / imgRect.height));
    const x0 = Math.min(roiStartNorm[0], nx);
    const y0 = Math.min(roiStartNorm[1], ny);
    const w = Math.abs(nx - roiStartNorm[0]);
    const h = Math.abs(ny - roiStartNorm[1]);
    roiLiveBox = [x0, y0, w, h];
    renderRoiOverlay(roiLiveBox);
  });

  stage.addEventListener("pointerup", (e) => {
    if (!roiDragging) return;
    roiDragging = false;
    try {
      stage.releasePointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    if (roiLiveBox && roiLiveBox[2] >= 0.03 && roiLiveBox[3] >= 0.03) {
      state.roiBox = roiLiveBox.map((v) => Math.round(v * 10000) / 10000);
      setRoiMode(false);
      renderRoiOverlay();
      showToast(
        `크롭 영역(${Math.round(state.roiBox[2] * 100)}%×${Math.round(state.roiBox[3] * 100)}%)이 적용됩니다.`,
        "ok"
      );
    } else {
      roiLiveBox = null;
      renderRoiOverlay();
    }
  });

  window.addEventListener("resize", () => renderRoiOverlay());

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
  form.append("engine", state.engine);

  // 공통 도면 전처리 강화 옵션
  form.append("auto_crop", el("optAutoCrop").checked ? "true" : "false");
  form.append("enhance_lines", el("optEnhanceLines").checked ? "true" : "false");
  form.append("upscale_low_res", el("optEnhanceLines").checked ? "true" : "false");
  form.append("invert_dark_bg", el("optInvertDark").checked ? "true" : "false");
  if (state.roiBox) {
    form.append("roi", JSON.stringify(state.roiBox));
  }

  if (state.engine === "vtracer") {
    form.append("trace_preset", state.tracePreset);
    if (el("optTraceMode").value) form.append("trace_mode", el("optTraceMode").value);
    if (el("optFilterSpeckle").value !== "") form.append("filter_speckle", el("optFilterSpeckle").value);
    if (el("optCornerThreshold").value !== "") form.append("corner_threshold", el("optCornerThreshold").value);
    if (el("optMaxColors").value !== "") form.append("max_colors", el("optMaxColors").value);
    form.append("group_by_color", el("optGroupColors").checked ? "true" : "false");
    form.append("drop_background", el("optDropBg").checked ? "true" : "false");
  } else {
    form.append("profile", el("optProfile").value);
    if (el("optQuant").value) form.append("quant", el("optQuant").value);
    if (el("optSamChunk").value) form.append("sam_chunk", el("optSamChunk").value);
    if (el("optMaxTokens").value) form.append("max_new_tokens", el("optMaxTokens").value);
    if (el("optOffload").value !== "") form.append("offload_vision", el("optOffload").value);
    form.append("resolution", String(state.resolution));
    form.append("preset", state.preset);
    if (el("optTemp").value !== "") form.append("temperature", el("optTemp").value);
    form.append("hybrid_guide", el("optHybridGuide").checked ? "true" : "false");
    form.append("hybrid_strip_text", el("optHybridStripText").checked ? "true" : "false");
  }

  setRunningUI(true);
  resetProgressBanner();
  startElapsedTimer();

  try {
    const res = await fetch("/api/convert", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "변환 요청이 거부되었습니다.");
    }
    state.activeJobId = data.job_id;
    listenJobEvents(data.job_id);
  } catch (err) {
    stopElapsedTimer();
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
  el("progElapsed").textContent = "소요 0.0초";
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
      state.jobStartedAt = performance.now() - ev.elapsed * 1000;
      el("progElapsed").textContent = `소요 ${formatDuration(ev.elapsed)}`;
    }
    if (ev.preview_tail) {
      const pre = el("liveCodeTail");
      pre.classList.remove("hidden");
      pre.textContent = ev.preview_tail;
      pre.scrollTop = pre.scrollHeight;
    }

    if (ev.stage === "complete") {
      stopElapsedTimer();
      es.close();
      state.eventSource = null;
      state.activeJobId = null;
      setRunningUI(false);
      el("progressBanner").classList.add("hidden");

      if (ev.status === "ok") {
        showToast(ev.message || "SVG 변환이 완료되었습니다.", "ok");
      } else if (ev.status === "cancelled" || ev.status === "repetition_loop") {
        showToast(ev.message || "변환이 중단되었습니다. 부분 출력이 저장되었습니다.", "warn");
      } else {
        showToast(ev.message || `변환 상태: ${ev.status}`, "err");
      }

      await refreshStatus();
      await loadHistory(ev.out_id);
    }
  };

  es.onerror = () => {
    stopElapsedTimer();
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
      const badgeCls =
        item.status === "ok"
          ? "badge-ok"
          : item.status === "cancelled" || item.status === "repetition_loop"
          ? "badge-warn"
          : "badge-err";
      const hasSeconds = typeof m.seconds === "number" && Number.isFinite(m.seconds);
      const durationCompact = hasSeconds ? formatDuration(m.seconds, true) : "-";
      const durationTitle = hasSeconds ? `소요 시간: ${formatDuration(m.seconds)} (${m.seconds}초)` : "소요 시간 정보 없음";
      const isVtracer = m.engine === "vtracer" || m.profile === "VTracer";
      const subText = isVtracer
        ? `VTracer · ${(m.path_count || 0).toLocaleString()} 패스 · ${m.layer_count || 0} 레이어`
        : `${m.hybrid_guide ? "하이브리드 · " : ""}${(m.quant || "-").toUpperCase()} · ${m.resolution || "-"}px · ${m.tokens_per_sec || 0} t/s`;

      btn.innerHTML = `
        <img class="history-thumb" src="${thumbSrc}" alt="" loading="lazy" />
        <div class="history-info">
          <div class="history-name" title="${item.id}">${item.name}</div>
          <div class="history-sub">${subText}</div>
          <div class="history-footer">
            <span class="badge ${badgeCls}">${item.status}</span>
            <span class="history-time" title="${durationTitle}">⏱ ${durationCompact}</span>
          </div>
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
  badge.classList.add(
    item.status === "ok"
      ? "badge-ok"
      : item.status === "cancelled" || item.status === "repetition_loop"
      ? "badge-warn"
      : "badge-err"
  );

  const m = item.meta || {};
  const hasSeconds = typeof m.seconds === "number" && Number.isFinite(m.seconds);
  const durationLabel = hasSeconds ? formatDuration(m.seconds) : "-";
  const isVtracer = m.engine === "vtracer" || m.profile === "VTracer";
  const chips = isVtracer
    ? [
        { text: `VTracer · ${(m.trace_preset || m.quant || "cad_color").toUpperCase()}` },
        { text: m.width && m.height ? `${m.width}×${m.height}px` : `${m.resolution || "-"}px` },
        { text: `${(m.path_count || 0).toLocaleString()} 패스 · ${m.layer_count || 0} 레이어` },
        {
          text: `⏱ 소요 ${durationLabel}`,
          cls: "metric-chip-time",
          title: hasSeconds ? `${m.seconds}초` : "",
        },
        { text: "CPU (VRAM 0 GiB)" },
      ]
    : [
        ...(m.hybrid_guide ? [{ text: "하이브리드 AI (실루엣+선화)" }] : []),
        { text: `${m.profile || "-"} · ${(m.quant || "-").toUpperCase()}` },
        { text: `${m.resolution || "-"}px` },
        { text: `${(m.new_tokens || 0).toLocaleString()} 토큰` },
        {
          text: `⏱ 소요 ${durationLabel}`,
          cls: "metric-chip-time",
          title: hasSeconds ? `${m.seconds}초` : "",
        },
        { text: `${m.tokens_per_sec || 0} tok/s` },
        { text: `VRAM ${m.peak_alloc_gb || 0} / ${m.peak_reserved_gb || 0} GiB` },
      ];
  el("metricsChips").innerHTML = chips
    .map(
      (c) =>
        `<span class="metric-chip${c.cls ? ` ${c.cls}` : ""}"${c.title ? ` title="${c.title}"` : ""}>${c.text}</span>`
    )
    .join("");

  resetZoom();
  renderViewMode();
}

function renderStageErrorCard(item) {
  const badge = el("stageErrorBadge");
  const titleEl = el("stageErrorTitle");
  const detailEl = el("stageErrorDetail");
  const guideEl = el("stageErrorGuide");
  const m = item.meta || {};
  const st = item.status || "error";

  badge.textContent = st;
  badge.className = `badge ${st === "cancelled" || st === "repetition_loop" ? "badge-warn" : "badge-err"}`;

  const titles = {
    invalid_xml: "AI가 생성한 SVG에 XML 구문 오류가 있습니다",
    repetition_loop: "AI 반복 루프가 감지되어 안전하게 자동 중단했습니다",
    incomplete: "완전한 </svg> 닫힘 태그까지 도달하지 못했습니다",
    oom: "GPU VRAM 부족(OOM)으로 중단되었습니다",
    cancelled: "사용자 요청으로 변환이 중단되었습니다",
  };
  titleEl.textContent = titles[st] || "변환 결과를 표시할 수 없습니다";
  detailEl.textContent = m.error || `상태: ${st} (원본 텍스트는 'SVG 코드' 탭에서 확인할 수 있습니다.)`;

  if (
    m.engine !== "vtracer" &&
    (st === "repetition_loop" || st === "invalid_xml") &&
    Number(m.temperature || 0) <= 0
  ) {
    guideEl.innerHTML =
      "<strong>원인 분석:</strong> 실사 사진이나 복잡한 이미지에 AI <code>CAD · 도면 (Temp 0.0)</code> + <code>얇은 선 선명화</code>를 함께 사용하면 그리디 반복 루프 및 XML 구문 붕괴가 발생할 수 있습니다.<br/>" +
      "<strong>권장 해결:</strong> 아래 버튼으로 <strong>VTracer 'PPT 제품 일러스트'</strong>(0.3초·글자/형상 보존) 또는 <strong>AI '사진 · 일러스트 (Temp 0.6)'</strong>로 전환해 다시 실행해 주세요.";
  } else if (st === "oom") {
    guideEl.innerHTML =
      "<strong>권장 해결:</strong> 고급 설정에서 양자화를 <code>NF4</code>로, SAM 청크를 <code>512~1024</code>로 낮추거나 VTracer(VRAM 0 GiB)를 사용해 주세요.";
  } else {
    guideEl.innerHTML =
      "부분 출력은 <code>raw.txt</code>에 보존되어 있습니다. 아래 <strong>원본 출력 코드 보기</strong>로 확인하거나 프리셋을 변경해 다시 시도해 주세요.";
  }
}

/* 뷰 모드 & 줌/팬 & 슬라이더 커튼 */
function renderViewMode() {
  const hasItem = Boolean(state.currentItem);
  const showError = hasItem && !state.currentItem.has_svg && state.viewMode !== "code";
  el("emptyStage").classList.toggle("hidden", hasItem);
  el("stageErrorCard").classList.toggle("hidden", !showError);
  if (showError) {
    renderStageErrorCard(state.currentItem);
  }
  el("viewSlider").classList.toggle("hidden", !hasItem || showError || state.viewMode !== "slider");
  el("viewSide").classList.toggle("hidden", !hasItem || showError || state.viewMode !== "side");
  el("viewSvg").classList.toggle("hidden", !hasItem || showError || state.viewMode !== "svg");
  el("viewCode").classList.toggle("hidden", !hasItem || state.viewMode !== "code");
  el("canvasControls").classList.toggle("hidden", state.viewMode === "code" || showError);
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

const NAMED_COLORS = {
  white: [255, 255, 255],
  black: [0, 0, 0],
  red: [255, 0, 0],
  green: [0, 128, 0],
  blue: [0, 0, 255],
  yellow: [255, 255, 0],
  cyan: [0, 255, 255],
  magenta: [255, 0, 255],
  gray: [128, 128, 128],
  grey: [128, 128, 128],
  silver: [192, 192, 192],
  orange: [255, 165, 0],
  purple: [128, 0, 128],
  navy: [0, 0, 128],
};

function parseCssColorToRgb(raw) {
  if (!raw) return null;
  const s = raw.trim().toLowerCase();
  if (!s || s === "none" || s === "transparent" || s === "inherit" || s.startsWith("url(")) {
    return null;
  }
  if (NAMED_COLORS[s]) return NAMED_COLORS[s];
  if (s.startsWith("#")) {
    const hex = s.slice(1);
    if (hex.length === 3) {
      return [
        parseInt(hex[0] + hex[0], 16),
        parseInt(hex[1] + hex[1], 16),
        parseInt(hex[2] + hex[2], 16),
      ];
    }
    if (hex.length === 6 || hex.length === 8) {
      return [
        parseInt(hex.slice(0, 2), 16),
        parseInt(hex.slice(2, 4), 16),
        parseInt(hex.slice(4, 6), 16),
      ];
    }
  }
  const m = s.match(/^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)/);
  if (m) {
    return [Number(m[1]), Number(m[2]), Number(m[3])].map((v) => Math.max(0, Math.min(255, Math.round(v))));
  }
  return null;
}

function rgbToHex(r, g, b) {
  const c = (v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0");
  return `#${c(r)}${c(g)}${c(b)}`;
}

function rgbLuminance(r, g, b) {
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

function mapColorForStyle(raw, mode, transparentBg = false) {
  const rgb = parseCssColorToRgb(raw);
  if (!rgb) return raw;
  const lum = rgbLuminance(rgb[0], rgb[1], rgb[2]);

  if (mode === "monochrome" || mode === "focus_dim") {
    const g = Math.round(lum);
    return rgbToHex(g, g, g);
  }
  if (mode === "blueprint") {
    const t = lum / 255; // 0 = black, 1 = white
    if (transparentBg) {
      // 흰 PPT 슬라이드용 코발트 블루프린트 팔레트
      const r = Math.round(24 + t * 195);
      const g = Math.round(58 + t * 172);
      const b = Math.round(138 + t * 116);
      return rgbToHex(r, g, b);
    }
    // 클래식 네이비 청사진(#0b2545) 위 시안/화이트 잉크 팔레트
    if (lum < 85) {
      return "#e0f2fe";
    }
    if (lum > 235) {
      return "#13345f";
    }
    const u = (lum - 85) / 150;
    const r = Math.round(125 - u * 96);
    const g = Math.round(211 - u * 140);
    const b = Math.round(252 - u * 126);
    return rgbToHex(r, g, b);
  }
  return raw;
}

function rewriteStyleColors(styleText, transformFn) {
  return styleText
    .split(";")
    .map((part) => {
      const idx = part.indexOf(":");
      if (idx === -1) return part;
      const prop = part.slice(0, idx).trim();
      const val = part.slice(idx + 1).trim();
      const low = prop.toLowerCase();
      if (low === "fill" || low === "stroke" || low === "stop-color") {
        return `${prop}:${transformFn(low, val)}`;
      }
      return part;
    })
    .join(";");
}

function getSvgViewBoxDims(root) {
  const vb = (root.getAttribute("viewBox") || "").trim();
  if (vb) {
    const parts = vb.split(/[\s,]+/).map(Number);
    if (parts.length === 4 && parts[2] > 0 && parts[3] > 0) {
      return { width: parts[2], height: parts[3] };
    }
  }
  const w = parseFloat(root.getAttribute("width") || "1024") || 1024;
  const h = parseFloat(root.getAttribute("height") || "1024") || 1024;
  return { width: w, height: h };
}

function isBackgroundLayerId(id) {
  const low = (id || "").trim().toLowerCase();
  return low === "background" || low === "bg" || low === "layer-background";
}

function ensureRecoloredDefClone(rootClone, origId, suffix, mode, opts) {
  const { transparentBg = false } = opts || {};
  const newId = `${origId}${suffix}`;
  const defsList = rootClone.querySelectorAll("defs");
  if (!defsList.length) return origId;
  const defs = defsList[0];
  if (defs.querySelector(`[id="${CSS.escape(newId)}"]`)) {
    return newId;
  }
  let orig = null;
  for (const d of defsList) {
    orig = d.querySelector(`[id="${CSS.escape(origId)}"]`);
    if (orig) break;
  }
  if (!orig) return origId;
  const tag = (orig.localName || orig.tagName || "").toLowerCase();

  const cloned = orig.cloneNode(true);
  cloned.setAttribute("id", newId);
  if (tag.includes("gradient")) {
    cloned.querySelectorAll("*").forEach((stop) => {
      const sc = stop.getAttribute("stop-color");
      if (sc) stop.setAttribute("stop-color", mapColorForStyle(sc, mode, transparentBg));
      const st = stop.getAttribute("style");
      if (st) stop.setAttribute("style", rewriteStyleColors(st, (_p, v) => mapColorForStyle(v, mode, transparentBg)));
    });
    defs.appendChild(cloned);
    return newId;
  }
  if (tag === "g" || tag === "symbol" || SHAPE_SVG_TAGS.has(tag)) {
    defs.appendChild(cloned);
    applyColorModeToNode(rootClone, cloned, mode, opts);
    return newId;
  }
  return origId;
}

function applyColorModeToNode(rootClone, node, mode, opts) {
  const { transparentBg = false, vbWidth = 1024 } = opts || {};
  const strokeW = Math.max(1, Math.min(3.5, vbWidth / 650)).toFixed(2);
  const suffix =
    mode === "lineart"
      ? "__la"
      : mode === "blueprint"
      ? transparentBg
        ? "__bp_t"
        : "__bp"
      : "__mono";
  const elements = [node, ...Array.from(node.querySelectorAll("*"))];

  for (const elem of elements) {
    const tag = (elem.localName || elem.tagName || "").toLowerCase();

    if (tag === "use") {
      const hrefAttr = elem.hasAttribute("href") ? "href" : elem.hasAttribute("xlink:href") ? "xlink:href" : null;
      const hrefVal = hrefAttr ? elem.getAttribute(hrefAttr) : null;
      if (hrefVal && hrefVal.startsWith("#")) {
        const mappedId = ensureRecoloredDefClone(rootClone, hrefVal.slice(1), suffix, mode, opts);
        elem.setAttribute(hrefAttr, `#${mappedId}`);
      }
      continue;
    }

    if (mode === "lineart") {
      if (tag === "text" || tag === "tspan") {
        elem.setAttribute("fill", "#1e293b");
        elem.setAttribute("stroke", "none");
        continue;
      }
      if (SHAPE_SVG_TAGS.has(tag) && tag !== "use" && tag !== "image") {
        const fill = (elem.getAttribute("fill") || "").trim();
        const lowFill = fill.toLowerCase();
        const rgb = parseCssColorToRgb(fill);
        if (lowFill === "none") {
          elem.setAttribute("stroke", "#1e293b");
          if (!elem.getAttribute("stroke-width")) elem.setAttribute("stroke-width", strokeW);
        } else if (rgb && rgbLuminance(rgb[0], rgb[1], rgb[2]) < 60) {
          elem.setAttribute("fill", "#1e293b");
          if (elem.getAttribute("stroke") && elem.getAttribute("stroke") !== "none") {
            elem.setAttribute("stroke", "#1e293b");
          }
        } else {
          elem.setAttribute("fill", "#ffffff");
          elem.setAttribute("stroke", "#1e293b");
          elem.setAttribute("stroke-width", strokeW);
          elem.setAttribute("stroke-linejoin", "round");
          elem.setAttribute("stroke-linecap", "round");
        }
      }
      continue;
    }

    // monochrome / blueprint / focus_dim
    for (const attr of ["fill", "stroke", "stop-color"]) {
      const val = elem.getAttribute(attr);
      if (!val) continue;
      const urlMatch = val.match(/url\(\s*['"]?#([^'")\s]+)['"]?\s*\)/);
      if (urlMatch) {
        const mappedId = ensureRecoloredDefClone(rootClone, urlMatch[1], suffix, mode, opts);
        elem.setAttribute(attr, `url(#${mappedId})`);
      } else {
        const nextVal = mapColorForStyle(val, mode, transparentBg);
        if (nextVal !== val) elem.setAttribute(attr, nextVal);
      }
    }
    const st = elem.getAttribute("style");
    if (st) {
      elem.setAttribute(
        "style",
        rewriteStyleColors(st, (_p, v) => {
          const m = v.match(/url\(\s*['"]?#([^'")\s]+)['"]?\s*\)/);
          if (m) {
            const mappedId = ensureRecoloredDefClone(rootClone, m[1], suffix, mode, opts);
            return `url(#${mappedId})`;
          }
          return mapColorForStyle(v, mode, transparentBg);
        })
      );
    }
  }
}

function syncPptControlsUI() {
  el("pptStyleBar").querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.pptStyle === state.pptStyle);
  });
  el("optExportNoBg").checked = state.exportNoBg;
  el("optSoftShadow").checked = state.softShadow;
  el("btnClearFocus").classList.toggle("hidden", state.focusIds.size === 0);

  const hasDetail = state.layers.some((l) => l.id === "outline-detail" || l.id === "lineart");
  const hasOuter = state.layers.some((l) => l.id === "outline-outer");
  el("rowDetailOpacity").classList.toggle("hidden", !hasDetail);
  el("rowOuterScale").classList.toggle("hidden", !hasOuter);
  el("finishSliders").classList.toggle("hidden", !hasDetail && !hasOuter);

  el("optDetailOpacity").value = String(state.detailOpacity);
  el("valDetailOpacity").textContent = `${state.detailOpacity}%`;
  el("optOuterScale").value = String(state.outerScale);
  el("valOuterScale").textContent = state.outerScale === 0 ? "OFF" : `${(state.outerScale / 100).toFixed(1)}×`;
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
  state.focusIds = new Set();
  state.pptStyle = "original";
  state.exportNoBg = false;
  state.softShadow = false;
  state.detailOpacity = 55;
  state.defaultDetailOpacity = 55;
  state.outerScale = 100;
  state.textItems = [];
  state.filteredSvgText = state.currentSvgText;
  syncPptControlsUI();
  renderTextEditor();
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
  const textItems = [];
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

    // 하위 도형/텍스트 개수 집계 및 <text> 편집 인덱스 태깅
    let shapeCount = SHAPE_SVG_TAGS.has(tag) ? 1 : 0;
    let textCount = 0;

    const registerTextNode = (tNode) => {
      const idx = textItems.length;
      const orig = tNode.textContent || "";
      tNode.setAttribute("data-svg-text-idx", String(idx));
      textItems.push({ idx, layerId, origText: orig, currentText: orig });
      textCount += 1;
    };

    if (tag === "text") {
      registerTextNode(child);
    }
    child.querySelectorAll("*").forEach((desc) => {
      const dt = (desc.localName || desc.tagName || "").toLowerCase();
      if (SHAPE_SVG_TAGS.has(dt)) shapeCount += 1;
      if (dt === "text") registerTextNode(desc);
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
  state.textItems = textItems;

  // 내부 선화 레이어의 초기 opacity 값을 슬라이더 기본값으로 동기화
  const detailLayer = layers.find((l) => l.id === "outline-detail" || l.id === "lineart");
  if (detailLayer) {
    const rawOp = parseFloat(detailLayer.node.getAttribute("opacity") || "1");
    const pct = Number.isFinite(rawOp) ? Math.round(Math.max(0, Math.min(1, rawOp)) * 100) : 100;
    state.defaultDetailOpacity = pct;
    state.detailOpacity = pct;
  }

  state.filteredSvgText = svgText;
  updateCodeView(svgText);
  syncPptControlsUI();
  renderTextEditor();
  renderLayerPanel();
}

function renderTextEditor() {
  const section = el("textEditorSection");
  const list = el("textEditorList");
  const count = state.textItems.length;
  el("textCountBadge").textContent = String(count);

  if (!count) {
    section.classList.add("hidden");
    list.innerHTML = "";
    return;
  }

  section.classList.remove("hidden");
  list.innerHTML = "";
  state.textItems.forEach((item) => {
    const row = document.createElement("div");
    row.className = "text-edit-row";

    const tagSpan = document.createElement("span");
    tagSpan.className = "text-edit-tag";
    tagSpan.title = item.layerId;
    tagSpan.textContent = item.layerId;

    const input = document.createElement("input");
    input.type = "text";
    input.className = "text-edit-input";
    input.value = item.currentText;
    input.placeholder = item.origText;
    input.title = `원본 텍스트: ${item.origText}`;
    input.addEventListener("input", () => {
      item.currentText = input.value;
      if (state.textEditTimer) clearTimeout(state.textEditTimer);
      state.textEditTimer = setTimeout(() => {
        applyLayerFilterToViewer();
      }, 90);
    });

    row.appendChild(tagSpan);
    row.appendChild(input);
    list.appendChild(row);
  });
}

function getVisibleLayerIds() {
  return state.layers.filter((l) => l.visible).map((l) => l.id);
}

function hasAnyTextEdits() {
  return state.textItems.some((item) => item.currentText !== item.origText);
}

function hasActiveClientTransforms(allLayersOn) {
  return (
    !allLayersOn ||
    state.pptStyle !== "original" ||
    state.exportNoBg ||
    state.softShadow ||
    state.detailOpacity !== state.defaultDetailOpacity ||
    state.outerScale !== 100 ||
    state.focusIds.size > 0 ||
    hasAnyTextEdits()
  );
}

function parseSvgViewBoxRect(root) {
  const vb = (root.getAttribute("viewBox") || "").trim();
  if (vb) {
    const parts = vb.split(/[\s,]+/).map(Number);
    if (parts.length === 4 && parts[2] > 0 && parts[3] > 0) {
      return { x: parts[0], y: parts[1], width: parts[2], height: parts[3] };
    }
  }
  const dims = getSvgViewBoxDims(root);
  return { x: 0, y: 0, width: dims.width, height: dims.height };
}

function buildClientFilteredSvg(includedIdSet) {
  if (!state.svgRootEl) return state.currentSvgText;
  const svgNs = "http://www.w3.org/2000/svg";
  const clone = state.svgRootEl.cloneNode(false);
  const vbRect = parseSvgViewBoxRect(clone);
  const maxDim = Math.max(vbRect.width, vbRect.height, 1);

  for (const sNode of state.sharedNodes) {
    clone.appendChild(sNode.cloneNode(true));
  }

  // 소프트 그림자(PPT 띄움 효과): 그림자가 잘리지 않도록 viewBox에 5% 여유를 주고 feDropShadow 필터 추가
  let shadowWrap = null;
  let pad = 0;
  if (state.softShadow) {
    pad = Math.max(12, Math.round(maxDim * 0.05));
    const nx = vbRect.x - pad;
    const ny = vbRect.y - pad;
    const nw = vbRect.width + pad * 2;
    const nh = vbRect.height + pad * 2;
    clone.setAttribute("viewBox", `${nx} ${ny} ${nw} ${nh}`);
    clone.setAttribute("width", String(Math.round(nw)));
    clone.setAttribute("height", String(Math.round(nh)));

    let defs = clone.querySelector("defs");
    if (!defs) {
      defs = clone.ownerDocument.createElementNS(svgNs, "defs");
      clone.insertBefore(defs, clone.firstChild);
    }
    const filterEl = clone.ownerDocument.createElementNS(svgNs, "filter");
    filterEl.setAttribute("id", "ppt-soft-shadow");
    filterEl.setAttribute("x", "-15%");
    filterEl.setAttribute("y", "-15%");
    filterEl.setAttribute("width", "130%");
    filterEl.setAttribute("height", "130%");
    const dropEl = clone.ownerDocument.createElementNS(svgNs, "feDropShadow");
    dropEl.setAttribute("dx", "0");
    dropEl.setAttribute("dy", String(Math.max(4, Math.round(maxDim * 0.013))));
    dropEl.setAttribute("stdDeviation", String(Math.max(5, Math.round(maxDim * 0.016))));
    dropEl.setAttribute("flood-color", "#0f172a");
    dropEl.setAttribute("flood-opacity", "0.24");
    filterEl.appendChild(dropEl);
    defs.appendChild(filterEl);

    shadowWrap = clone.ownerDocument.createElementNS(svgNs, "g");
    shadowWrap.setAttribute("id", "ppt-shadow-group");
    shadowWrap.setAttribute("filter", "url(#ppt-soft-shadow)");
  }

  // 클래식 블루프린트 배경(배경 제외가 꺼져 있을 때)
  if (state.pptStyle === "blueprint" && !state.exportNoBg) {
    const bgRect = clone.ownerDocument.createElementNS(svgNs, "rect");
    bgRect.setAttribute("x", String(vbRect.x - pad));
    bgRect.setAttribute("y", String(vbRect.y - pad));
    bgRect.setAttribute("width", String(vbRect.width + pad * 2));
    bgRect.setAttribute("height", String(vbRect.height + pad * 2));
    bgRect.setAttribute("fill", "#0b2545");
    clone.appendChild(bgRect);
  } else if (state.softShadow && !state.exportNoBg) {
    // 그림자 여백 확장 시 흰 배경도 함께 채워 경계가 끊기지 않게 유지
    const hasVisibleBg = state.layers.some((l) => isBackgroundLayerId(l.id) && includedIdSet.has(l.id));
    if (hasVisibleBg) {
      const bgPadRect = clone.ownerDocument.createElementNS(svgNs, "rect");
      bgPadRect.setAttribute("x", String(vbRect.x - pad));
      bgPadRect.setAttribute("y", String(vbRect.y - pad));
      bgPadRect.setAttribute("width", String(vbRect.width + pad * 2));
      bgPadRect.setAttribute("height", String(vbRect.height + pad * 2));
      bgPadRect.setAttribute("fill", "#ffffff");
      clone.appendChild(bgPadRect);
    }
  }

  const hasFocus = state.focusIds.size > 0;

  for (const layer of state.layers) {
    if (!includedIdSet.has(layer.id)) continue;
    const isBg = isBackgroundLayerId(layer.id);
    if (isBg && (state.exportNoBg || state.pptStyle === "blueprint")) {
      continue;
    }

    // 마감 슬라이더 0% 처리
    if ((layer.id === "outline-detail" || layer.id === "lineart") && state.detailOpacity === 0) {
      continue;
    }
    if (layer.id === "outline-outer" && state.outerScale === 0) {
      continue;
    }

    const layerClone = layer.node.cloneNode(true);

    // 1. 사용자 <text> 오타 수정 반영 및 임시 태깅 속성 제거
    const applyTextUpdate = (tNode) => {
      const idxAttr = tNode.getAttribute("data-svg-text-idx");
      if (idxAttr !== null) {
        const item = state.textItems[Number(idxAttr)];
        if (item && item.currentText !== item.origText) {
          const tspans = tNode.querySelectorAll("tspan");
          if (tspans.length === 1) {
            tspans[0].textContent = item.currentText;
          } else {
            tNode.textContent = item.currentText;
          }
        }
        tNode.removeAttribute("data-svg-text-idx");
      }
    };
    if (layerClone.hasAttribute && layerClone.hasAttribute("data-svg-text-idx")) {
      applyTextUpdate(layerClone);
    }
    layerClone.querySelectorAll("[data-svg-text-idx]").forEach(applyTextUpdate);

    // 2. 마감 슬라이더 적용 (선화 강도 / 외곽선 굵기)
    if (
      (layer.id === "outline-detail" || layer.id === "lineart") &&
      state.detailOpacity !== state.defaultDetailOpacity
    ) {
      layerClone.setAttribute("opacity", (state.detailOpacity / 100).toFixed(2));
    }
    if (layer.id === "outline-outer" && state.outerScale !== 100) {
      const baseSw = parseFloat(layer.node.getAttribute("stroke-width") || "2.5") || 2.5;
      layerClone.setAttribute("stroke-width", (baseSw * (state.outerScale / 100)).toFixed(2));
    }

    // 3. PPT 스타일 프리셋 적용 (배경 제외 대상은 제외)
    if (!isBg && state.pptStyle !== "original") {
      applyColorModeToNode(clone, layerClone, state.pptStyle, {
        transparentBg: state.exportNoBg,
        vbWidth: vbRect.width,
      });
    }

    // 4. ★ 핵심 부품 강조 모드 (선택 외 레이어는 모노톤 + 24% 투명도)
    if (hasFocus && !isBg && !state.focusIds.has(layer.id)) {
      if (state.pptStyle === "original") {
        applyColorModeToNode(clone, layerClone, "focus_dim", {
          transparentBg: state.exportNoBg,
          vbWidth: vbRect.width,
        });
      }
      layerClone.setAttribute("opacity", "0.24");
    }

    if (shadowWrap && !isBg) {
      shadowWrap.appendChild(layerClone);
    } else {
      clone.appendChild(layerClone);
    }
  }

  if (shadowWrap && shadowWrap.childNodes.length > 0) {
    clone.appendChild(shadowWrap);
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
  if (!hasActiveClientTransforms(allOn)) {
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
  syncPptControlsUI();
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

function toggleLayerFocus(layerId) {
  if (state.focusIds.has(layerId)) {
    state.focusIds.delete(layerId);
  } else {
    state.focusIds.add(layerId);
    const target = state.layers.find((l) => l.id === layerId);
    if (target) target.visible = true;
  }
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
  const hasVisibleSvg = Boolean(state.currentItem?.has_svg) && (!hasLayers || visibleCount > 0);
  el("btnLayersAll").disabled = !hasLayers;
  el("btnLayersNone").disabled = !hasLayers;
  el("btnLayersInvert").disabled = !hasLayers;
  el("btnCopyPng").disabled = !hasVisibleSvg;
  el("btnDownloadPng").disabled = !hasVisibleSvg;
  el("btnExportPptSvg").disabled = !hasVisibleSvg;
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
    const isFocused = state.focusIds.has(layer.id);
    const row = document.createElement("div");
    row.className = "layer-item";
    if (!layer.visible) row.classList.add("muted-layer");
    if (state.soloId === layer.id) row.classList.add("solo-layer");
    if (isFocused) row.classList.add("focus-layer");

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
        <button type="button" class="layer-focus-btn ${isFocused ? "active" : ""}" title="PPT 핵심 부품 강조 (이 레이어만 컬러 유지, 나머지는 모노톤·흐리게)">★</button>
        <button type="button" class="layer-solo-btn ${state.soloId === layer.id ? "active" : ""}" title="이 레이어만 단독 보기 (다시 클릭 시 복구)">S</button>
        <button type="button" class="layer-dl-btn" title="이 레이어만 개별 SVG로 다운로드">${dlSvg}</button>
      </div>
    `;

    row.querySelector(".layer-eye-btn").addEventListener("click", () => toggleLayerVisibility(layer.id));
    row.querySelector(".layer-meta").addEventListener("click", () => toggleLayerVisibility(layer.id));
    row.querySelector(".layer-focus-btn").addEventListener("click", () => toggleLayerFocus(layer.id));
    row.querySelector(".layer-solo-btn").addEventListener("click", () => toggleLayerSolo(layer.id));
    row.querySelector(".layer-dl-btn").addEventListener("click", () => exportLayersFromServer([layer.id], "svg"));

    list.appendChild(row);
  });
}

/* ================= PPT 투명 PNG 렌더링 · 클립보드 복사 · PPT SVG 저장 ================= */

async function renderSvgToPngBlob(svgText, maxSide = 2048) {
  const parser = new DOMParser();
  const doc = parser.parseFromString(svgText, "image/svg+xml");
  const root = doc.documentElement;
  if (!root || root.localName !== "svg" || doc.querySelector("parsererror")) {
    throw new Error("유효한 SVG가 아니어서 PNG로 렌더링할 수 없습니다.");
  }

  const dims = getSvgViewBoxDims(root);
  const scale = maxSide / Math.max(dims.width, dims.height, 1);
  const targetW = Math.max(1, Math.round(dims.width * scale));
  const targetH = Math.max(1, Math.round(dims.height * scale));

  if (!root.getAttribute("xmlns")) {
    root.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  }
  root.setAttribute("width", String(targetW));
  root.setAttribute("height", String(targetH));

  const sizedSvg = new XMLSerializer().serializeToString(root);
  const svgBlob = new Blob([sizedSvg], { type: "image/svg+xml;charset=utf-8" });
  const blobUrl = URL.createObjectURL(svgBlob);

  try {
    const img = await new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("SVG 이미지 디코딩에 실패했습니다."));
      image.src = blobUrl;
    });

    const canvas = document.createElement("canvas");
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, targetW, targetH);
    ctx.drawImage(img, 0, 0, targetW, targetH);

    const pngBlob = await new Promise((resolve, reject) => {
      canvas.toBlob((blob) => {
        if (blob) resolve(blob);
        else reject(new Error("PNG 인코딩에 실패했습니다."));
      }, "image/png");
    });
    return { blob: pngBlob, width: targetW, height: targetH };
  } finally {
    URL.revokeObjectURL(blobUrl);
  }
}

async function copyCurrentAsPng() {
  const svgText = state.filteredSvgText || state.currentSvgText;
  if (!svgText || !state.currentItem) return;
  const stem = state.currentItem.name.replace(/\.[^.]+$/, "");
  try {
    const { blob, width, height } = await renderSvgToPngBlob(svgText, 2048);
    if (navigator.clipboard && typeof ClipboardItem !== "undefined") {
      await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
      showToast(`투명 PNG(${width}×${height})를 복사했습니다. PPT에서 Ctrl+V로 붙여넣으세요!`, "ok");
    } else {
      downloadBlob(blob, `${stem}__ppt.png`);
      showToast("클립보드 이미지 API 미지원 브라우저라 PNG 파일로 저장했습니다.", "warn");
    }
  } catch (err) {
    // 비-HTTPS LAN 접속 등 클립보드 권한 차단 시 자동 다운로드 폴백
    try {
      const { blob } = await renderSvgToPngBlob(svgText, 2048);
      downloadBlob(blob, `${stem}__ppt.png`);
      showToast("클립보드 직접 복사가 제한되어 투명 PNG 파일로 대신 저장했습니다.", "warn");
    } catch (inner) {
      showToast(`PNG 변환 실패: ${inner.message || err.message}`, "err");
    }
  }
}

async function downloadCurrentAsPng() {
  const svgText = state.filteredSvgText || state.currentSvgText;
  if (!svgText || !state.currentItem) return;
  const stem = state.currentItem.name.replace(/\.[^.]+$/, "");
  try {
    const { blob, width, height } = await renderSvgToPngBlob(svgText, 2048);
    downloadBlob(blob, `${stem}__ppt.png`);
    showToast(`고해상도 투명 PNG(${width}×${height})를 저장했습니다.`, "ok");
  } catch (err) {
    showToast(`PNG 저장 실패: ${err.message}`, "err");
  }
}

async function exportPptCompatibleSvg() {
  const svgText = state.filteredSvgText || state.currentSvgText;
  if (!svgText || !state.currentItem) return;
  const stem = state.currentItem.name.replace(/\.[^.]+$/, "");
  try {
    const res = await fetch("/api/export/ppt-svg", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        svg_text: svgText,
        item_id: state.currentItem.id,
        filename_prefix: stem,
        inline_use: true,
        flatten_patterns: true,
        remove_background: state.exportNoBg,
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "PPT 호환 SVG 변환에 실패했습니다.");
    }
    const statsRaw = res.headers.get("X-PPT-Sanitize-Stats");
    const blob = await res.blob();
    downloadBlob(blob, `${stem}__ppt.svg`);

    let detail = "";
    if (statsRaw) {
      try {
        const s = JSON.parse(statsRaw);
        const parts = [];
        if (s.inlined_uses > 0) parts.push(`<use> ${s.inlined_uses}개 인라인`);
        if (s.replaced_patterns > 0 || s.removed_pattern_defs > 0) {
          parts.push(`<pattern> ${Math.max(s.replaced_patterns, s.removed_pattern_defs)}개 정리`);
        }
        if (s.removed_background > 0) parts.push("배경 제거");
        if (parts.length) detail = ` (${parts.join(" · ")})`;
      } catch {
        // ignore
      }
    }
    showToast(`PPT 호환 SVG를 저장했습니다${detail}.`, "ok");
  } catch (err) {
    showToast(err.message, "err");
  }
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

  // PPT 스타일 프리셋 전환
  el("pptStyleBar").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.pptStyle = btn.dataset.pptStyle;
    syncPptControlsUI();
    applyLayerFilterToViewer();
  });

  // 배경 제외 (투명 출력) / 소프트 그림자 토글
  el("optExportNoBg").addEventListener("change", () => {
    state.exportNoBg = el("optExportNoBg").checked;
    applyLayerFilterToViewer();
  });

  el("optSoftShadow").addEventListener("change", () => {
    state.softShadow = el("optSoftShadow").checked;
    applyLayerFilterToViewer();
  });

  // 마감 슬라이더 (내부 선화 강도 / 외곽선 굵기)
  el("optDetailOpacity").addEventListener("input", () => {
    state.detailOpacity = Number(el("optDetailOpacity").value);
    el("valDetailOpacity").textContent = `${state.detailOpacity}%`;
    applyLayerFilterToViewer();
  });

  el("optOuterScale").addEventListener("input", () => {
    state.outerScale = Number(el("optOuterScale").value);
    el("valOuterScale").textContent = state.outerScale === 0 ? "OFF" : `${(state.outerScale / 100).toFixed(1)}×`;
    applyLayerFilterToViewer();
  });

  // ★ 강조 모두 해제
  el("btnClearFocus").addEventListener("click", () => {
    state.focusIds.clear();
    applyLayerFilterToViewer();
  });

  // PPT 투명 PNG 복사 / PNG 저장 / PPT 호환 SVG 저장
  el("btnCopyPng").addEventListener("click", copyCurrentAsPng);
  el("btnDownloadPng").addEventListener("click", downloadCurrentAsPng);
  el("btnExportPptSvg").addEventListener("click", exportPptCompatibleSvg);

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
    if (!ids.length) return;
    if (hasActiveClientTransforms(true)) {
      const stem = state.currentItem.name.replace(/\.[^.]+$/, "");
      const text = state.filteredSvgText || state.currentSvgText;
      downloadBlob(new Blob([text], { type: "image/svg+xml;charset=utf-8" }), `${stem}__edited.svg`);
      showToast("편집·스타일이 반영된 SVG를 저장했습니다.", "ok");
    } else {
      exportLayersFromServer(ids, "svg");
    }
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
  // 변환 엔진 탭 (정밀 트레이싱 / AI 시맨틱)
  el("engineSegment").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    applyEngineUI(btn.dataset.engine);
  });

  // VTracer 프리셋 버튼
  el("tracePresetGrid").addEventListener("click", (e) => {
    const btn = e.target.closest(".preset-btn");
    if (!btn) return;
    selectTracePreset(btn.dataset.tracePreset);
  });

  // AI 프리셋 버튼
  el("presetGrid").addEventListener("click", (e) => {
    const btn = e.target.closest(".preset-btn");
    if (!btn) return;
    selectAiPreset(btn.dataset.preset);
  });

  // 사진+Temp0 경고 배너의 원클릭 전환 버튼
  el("btnSwitchAiPhotoPreset").addEventListener("click", () => {
    selectAiPreset("photo");
    el("optTemp").value = "";
    showToast("AI '사진 · 일러스트 (Temp 0.6)' 프리셋으로 전환했습니다.", "ok");
  });

  // 에러 진단 카드 액션 버튼 3종
  el("btnErrSwitchVtracer").addEventListener("click", () => {
    applyEngineUI("vtracer");
    selectTracePreset("ppt_illustration");
    showToast("VTracer 'PPT 기술 일러스트 (컬러+선화)'로 전환했습니다. 좌측에서 바로 변환해 보세요.", "ok");
  });
  el("optHybridGuide").addEventListener("change", syncHybridControlsUI);
  syncHybridControlsUI();

  el("btnErrSwitchAiPhoto").addEventListener("click", () => {
    applyEngineUI("ai");
    selectAiPreset("photo");
    el("optHybridGuide").checked = true;
    syncHybridControlsUI();
    el("optTemp").value = "";
    showToast("AI '사진 · 일러스트 (Temp 0.6) + 하이브리드 외곽 보정'으로 전환했습니다.", "ok");
  });
  el("btnErrViewRaw").addEventListener("click", () => {
    state.viewMode = "code";
    el("viewModeTabs").querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === "code");
    });
    renderViewMode();
  });

  el("optTemp").addEventListener("input", updateAiPhotoWarning);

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
  applyEngineUI("vtracer");
  setSplit(50);

  await Promise.all([refreshStatus(), loadSamples(), loadHistory()]);
}

bootstrap();
