"""Unlimited-SVG 로컬 웹 스튜디오 FastAPI 백엔드 서버."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import uuid
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# 긴 SVG 생성(10K~30K 토큰) 시 DynamicCache 단편화로 reserved VRAM이 폭증하는 것을 방지
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "garbage_collection_threshold:0.8,max_split_size_mb:128",
)
# 폐쇄망(오프라인) 환경에서 Hugging Face Hub 네트워크 조회 및 타임아웃 지연을 차단
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from svg_make.engine import SvgEngine, get_gpu_status
from svg_make.layers import (
    build_filtered_svg,
    export_layers_zip,
    parse_svg_layers,
    save_split_layers,
)
from svg_make.ppt_export import sanitize_svg_for_ppt
from svg_make.preprocess import PreprocessOptions
from svg_make.profiles import (
    PROFILES,
    apply_overrides,
    estimate_memory_gb,
    select_profile,
)
from svg_make.tracer import TRACE_PRESETS, trace_image

TEMPERATURE_PRESETS: dict[str, float] = {
    "cad": 0.0,
    "chart": 0.0,
    "diagram": 0.0,
    "photo": 0.6,
}

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _configure_utf8_console() -> None:
    """한국어 Windows 콘솔(cp949) 인코딩 오류를 방지한다."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def _format_duration(seconds: float) -> str:
    """초 단위 소요 시간을 읽기 쉬운 한글 형식(예: 1분 9.1초)으로 변환한다."""
    if seconds < 60:
        return f"{seconds:.1f}초"
    mins, rem = divmod(seconds, 60)
    hours, mins = divmod(int(mins), 60)
    if hours > 0:
        return f"{hours}시간 {mins}분 {round(rem)}초"
    return f"{mins}분 {rem:.1f}초"


def _safe_stem(filename: str) -> str:
    """파일명에서 안전한 디렉터리 이름용 stem을 추출한다."""
    stem = Path(filename).stem
    cleaned = re.sub(r"[^0-9A-Za-z가-힣_\-]+", "_", stem).strip("_")
    return cleaned[:48] or "image"


def _safe_resolve_under(base_dir: Path, rel_path: str) -> Path:
    """경로 순회(Path Traversal) 공격을 차단하며 하위 경로를 해석한다."""
    base_resolved = base_dir.resolve()
    target = (base_resolved / rel_path).resolve()
    if not target.is_relative_to(base_resolved):
        raise HTTPException(status_code=403, detail="허용되지 않은 경로입니다.")
    return target


@dataclass
class _JobState:
    """단일 변환 작업의 상태 및 실시간 이벤트 큐."""

    job_id: str
    image_name: str
    out_rel_id: str
    created_at: float = field(default_factory=time.time)
    status: str = "queued"  # queued | running | ok | incomplete | invalid_xml | oom | cancelled | error
    cancel_event: threading.Event = field(default_factory=threading.Event)
    cond: threading.Condition = field(default_factory=threading.Condition)
    events: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] | None = None
    done: bool = False

    def push_event(self, payload: dict[str, Any]) -> None:
        with self.cond:
            self.events.append(payload)
            self.cond.notify_all()

    def finish(self, status: str, result: dict[str, Any] | None, message: str) -> None:
        with self.cond:
            self.status = status
            self.result = result
            self.done = True
            self.events.append(
                {
                    "stage": "complete",
                    "status": status,
                    "message": message,
                    "out_id": self.out_rel_id,
                    "result": result,
                }
            )
            self.cond.notify_all()


class EstimateRequest(BaseModel):
    """예상 VRAM 계산 요청 스키마."""

    profile: str = "auto"
    quant: str | None = None
    sam_chunk: int | None = None
    max_new_tokens: int | None = None
    offload_vision: bool | None = None
    resolution: int = 2048


class LayerExportRequest(BaseModel):
    """레이어 필터 조합 및 개별 분리 내보내기 요청 스키마."""

    item_id: str
    layer_ids: list[str] | None = None
    filename_prefix: str | None = None


class PptSvgExportRequest(BaseModel):
    """PowerPoint 호환 정리 SVG 내보내기 요청 스키마."""

    svg_text: str | None = None
    item_id: str | None = None
    layer_ids: list[str] | None = None
    filename_prefix: str | None = None
    inline_use: bool = True
    flatten_patterns: bool = True
    remove_background: bool = False


def _parse_roi_param(roi: str | None) -> tuple[float, float, float, float] | None:
    """폼 파라미터(JSON 배열 또는 쉼표 구분 문자열)를 정규화 ROI 튜플(x, y, w, h)로 파싱한다."""
    if roi is None or not roi.strip():
        return None
    raw = roi.strip()
    try:
        if raw.startswith("["):
            parsed = json.loads(raw)
            if not isinstance(parsed, list) or len(parsed) != 4:
                raise ValueError("ROI 배열은 4개 숫자여야 합니다.")
            vals = [float(v) for v in parsed]
        else:
            parts = [p.strip() for p in raw.split(",")]
            if len(parts) != 4:
                raise ValueError("ROI는 x,y,w,h 4개 값이어야 합니다.")
            vals = [float(p) for p in parts]
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"잘못된 ROI 영역 형식입니다: {exc}"
        ) from exc

    rx, ry, rw, rh = vals
    rx = max(0.0, min(0.99, rx))
    ry = max(0.0, min(0.99, ry))
    rw = max(0.0, min(1.0 - rx, rw))
    rh = max(0.0, min(1.0 - ry, rh))
    if rw < 0.02 or rh < 0.02:
        raise HTTPException(
            status_code=400, detail="선택한 ROI 영역이 너무 작습니다(최소 2% 이상)."
        )
    if rx <= 0.002 and ry <= 0.002 and rw >= 0.996 and rh >= 0.996:
        return None
    return (rx, ry, rw, rh)


def _resolve_profile(
    *,
    profile_name: str,
    quant: str | None,
    sam_chunk: int | None,
    max_new_tokens: int | None,
    offload_vision: bool | None,
    gpu_info: dict[str, Any],
) -> tuple[Any, list[str]]:
    """요청 파라미터와 GPU 정보를 바탕으로 최종 Profile과 경고 목록을 계산한다."""
    warnings: list[str] = []
    if profile_name == "auto":
        if gpu_info.get("available"):
            effective_free = float(
                gpu_info.get("effective_free_gb", gpu_info["free_gb"])
            )
            profile, auto_warnings = select_profile(
                total_gb=float(gpu_info["total_gb"]),
                free_gb=effective_free,
            )
            warnings.extend(auto_warnings)
        else:
            profile = PROFILES["P6"]
            warnings.append("CUDA GPU를 감지하지 못해 기본 P6 프로파일로 표시합니다.")
    else:
        if profile_name not in PROFILES:
            raise HTTPException(
                status_code=400, detail=f"알 수 없는 프로파일입니다: {profile_name}"
            )
        profile = PROFILES[profile_name]

    try:
        profile = apply_overrides(
            profile,
            quant=quant or None,
            sam_chunk=sam_chunk,
            max_new_tokens=max_new_tokens,
            offload_vision=offload_vision,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return profile, warnings


def create_app(
    *,
    workspace_dir: Path | None = None,
    engine: SvgEngine | None = None,
) -> FastAPI:
    """FastAPI 애플리케이션 인스턴스를 생성한다."""
    root_dir = (workspace_dir or Path.cwd()).resolve()
    samples_dir = root_dir / "samples"
    outputs_dir = root_dir / "outputs"
    model_dir = root_dir / "models" / "Unlimited-SVG"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    svg_engine = engine or SvgEngine()
    jobs: dict[str, _JobState] = {}
    active_job_lock = threading.Lock()
    active_job_id: dict[str, str | None] = {"current": None}

    app = FastAPI(title="Unlimited-SVG Studio", version="0.1.0")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        gpu = get_gpu_status()
        with active_job_lock:
            cur_id = active_job_id["current"]
            cur_job = jobs.get(cur_id) if cur_id else None
        return {
            "gpu": gpu,
            "model_ready": model_dir.exists(),
            "model_dir": str(model_dir),
            "loaded_model": svg_engine.loaded_info,
            "profiles": {
                k: {
                    "name": v.name,
                    "quant": v.quant,
                    "offload_vision": v.offload_vision,
                    "sam_chunk": v.sam_chunk,
                    "max_new_tokens": v.max_new_tokens,
                }
                for k, v in PROFILES.items()
            },
            "presets": TEMPERATURE_PRESETS,
            "trace_presets": {
                k: {
                    "name": v.name,
                    "label": v.label,
                    "description": v.description,
                    "clustering": v.clustering,
                    "mode": v.mode,
                    "filter_speckle": v.filter_speckle,
                    "corner_threshold": v.corner_threshold,
                }
                for k, v in TRACE_PRESETS.items()
            },
            "active_job": (
                {
                    "job_id": cur_job.job_id,
                    "image_name": cur_job.image_name,
                    "status": cur_job.status,
                }
                if cur_job and not cur_job.done
                else None
            ),
        }

    @app.post("/api/estimate")
    def api_estimate(req: EstimateRequest) -> dict[str, Any]:
        gpu = get_gpu_status()
        profile, warnings = _resolve_profile(
            profile_name=req.profile,
            quant=req.quant,
            sam_chunk=req.sam_chunk,
            max_new_tokens=req.max_new_tokens,
            offload_vision=req.offload_vision,
            gpu_info=gpu,
        )
        if req.resolution == 1024:
            warnings.append("1024 해상도는 빠른 테스트용이며 정밀도는 2048이 권장됩니다.")
        mem = estimate_memory_gb(profile, resolution=req.resolution)
        return {
            "profile": {
                "name": profile.name,
                "quant": profile.quant,
                "offload_vision": profile.offload_vision,
                "sam_chunk": profile.sam_chunk,
                "max_new_tokens": profile.max_new_tokens,
            },
            "resolution": req.resolution,
            "memory": mem,
            "warnings": warnings,
        }

    @app.get("/api/samples")
    def api_samples() -> list[dict[str, Any]]:
        if not samples_dir.exists():
            return []
        items: list[dict[str, Any]] = []
        for p in sorted(samples_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                items.append(
                    {
                        "name": p.name,
                        "size_kb": round(p.stat().st_size / 1024, 1),
                        "url": f"/api/samples/{urllib.parse.quote(p.name)}",
                    }
                )
        return items

    @app.get("/api/samples/{filename}")
    def api_sample_file(filename: str) -> FileResponse:
        target = _safe_resolve_under(samples_dir, filename)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="샘플 이미지를 찾을 수 없습니다.")
        return FileResponse(target)

    @app.get("/api/history")
    def api_history() -> list[dict[str, Any]]:
        if not outputs_dir.exists():
            return []
        entries: list[tuple[float, dict[str, Any]]] = []
        for run_json in outputs_dir.rglob("run.json"):
            folder = run_json.parent
            try:
                meta = json.loads(run_json.read_text(encoding="utf-8"))
            except Exception:
                continue
            rel = folder.relative_to(outputs_dir).as_posix()
            encoded_rel = "/".join(urllib.parse.quote(part) for part in rel.split("/"))
            mtime = run_json.stat().st_mtime
            input_png = folder / "input.png"
            output_svg = folder / "output.svg"
            raw_txt = folder / "raw.txt"
            compare_html = folder / "compare.html"

            src_name = Path(
                str(meta.get("orig_filename") or meta.get("input_image") or folder.name)
            ).name
            entries.append(
                (
                    mtime,
                    {
                        "id": rel,
                        "name": src_name,
                        "timestamp": dt.datetime.fromtimestamp(mtime).strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "status": meta.get("status", "unknown"),
                        "has_input": input_png.is_file(),
                        "has_svg": output_svg.is_file(),
                        "has_raw": raw_txt.is_file(),
                        "has_compare": compare_html.is_file(),
                        "input_url": f"/api/outputs/{encoded_rel}/input.png"
                        if input_png.is_file()
                        else None,
                        "svg_url": f"/api/outputs/{encoded_rel}/output.svg"
                        if output_svg.is_file()
                        else None,
                        "raw_url": f"/api/outputs/{encoded_rel}/raw.txt"
                        if raw_txt.is_file()
                        else None,
                        "compare_url": f"/api/outputs/{encoded_rel}/compare.html"
                        if compare_html.is_file()
                        else None,
                        "meta": meta,
                    },
                )
            )
        entries.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in entries[:40]]

    @app.get("/api/outputs/{rel_path:path}")
    def api_output_file(rel_path: str) -> FileResponse:
        target = _safe_resolve_under(outputs_dir, rel_path)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="결과 파일을 찾을 수 없습니다.")
        media_type = None
        if target.suffix.lower() == ".svg":
            media_type = "image/svg+xml"
        elif target.suffix.lower() == ".txt":
            media_type = "text/plain; charset=utf-8"
        return FileResponse(target, media_type=media_type)

    def _read_item_svg(item_id: str) -> tuple[Path, str, str]:
        """item_id에 해당하는 출력 폴더, SVG 텍스트, 원본 stem을 반환한다."""
        folder = _safe_resolve_under(outputs_dir, item_id)
        svg_path = folder / "output.svg"
        if not svg_path.is_file():
            raise HTTPException(
                status_code=404, detail="해당 결과에 output.svg 파일이 없습니다."
            )
        stem = folder.name
        run_json = folder / "run.json"
        if run_json.is_file():
            try:
                meta = json.loads(run_json.read_text(encoding="utf-8"))
                if meta.get("input_image"):
                    stem = _safe_stem(Path(str(meta["input_image"])).name)
            except Exception:
                pass
        return folder, svg_path.read_text(encoding="utf-8"), stem

    @app.get("/api/layers")
    def api_layers(item_id: str) -> dict[str, Any]:
        """결과 SVG의 최상위 레이어 목록과 요소 통계를 반환한다."""
        _, svg_text, stem = _read_item_svg(item_id)
        try:
            layers = parse_svg_layers(svg_text)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"SVG 파싱 실패: {exc}") from exc
        return {
            "item_id": item_id,
            "stem": stem,
            "count": len(layers),
            "layers": [ly.to_dict(include_svg=False) for ly in layers],
        }

    @app.post("/api/layers/export-svg")
    def api_layers_export_svg(req: LayerExportRequest) -> Response:
        """선택된 레이어들만 조합한 SVG 파일을 다운로드 응답으로 반환한다."""
        _, svg_text, stem = _read_item_svg(req.item_id)
        layers = parse_svg_layers(svg_text)
        ids = req.layer_ids if req.layer_ids is not None else [ly.id for ly in layers]
        filtered = build_filtered_svg(svg_text, ids)
        prefix = _safe_stem(req.filename_prefix) if req.filename_prefix else stem
        suffix = ids[0] if len(ids) == 1 else f"selected_{len(ids)}layers"
        fname = f"{prefix}__{_safe_stem(suffix)}.svg"
        encoded = urllib.parse.quote(fname)
        return Response(
            content=filtered.encode("utf-8"),
            media_type="image/svg+xml; charset=utf-8",
            headers={
                "Content-Disposition": f"attachment; filename=\"layer.svg\"; filename*=UTF-8''{encoded}"
            },
        )

    @app.post("/api/layers/export-zip")
    def api_layers_export_zip(req: LayerExportRequest) -> Response:
        """선택된 각 레이어를 개별 SVG 파일로 분리해 ZIP으로 묶어 반환한다."""
        _, svg_text, stem = _read_item_svg(req.item_id)
        zip_bytes = export_layers_zip(
            svg_text,
            stem=req.filename_prefix or stem,
            included_ids=req.layer_ids,
        )
        fname = f"{_safe_stem(req.filename_prefix or stem)}_layers.zip"
        encoded = urllib.parse.quote(fname)
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={
                "Content-Disposition": f"attachment; filename=\"layers.zip\"; filename*=UTF-8''{encoded}"
            },
        )

    @app.post("/api/layers/save-local")
    def api_layers_save_local(req: LayerExportRequest) -> dict[str, Any]:
        """선택된 레이어들을 outputs/<item_id>/layers/ 폴더에 개별 SVG로 저장한다."""
        folder, svg_text, _ = _read_item_svg(req.item_id)
        layers_dir = folder / "layers"
        saved = save_split_layers(
            svg_text, layers_dir, included_ids=req.layer_ids
        )
        return {
            "saved_dir": str(layers_dir),
            "count": len(saved),
            "files": [p.name for p in saved],
        }

    @app.post("/api/export/ppt-svg")
    def api_export_ppt_svg(req: PptSvgExportRequest) -> Response:
        """SVG를 PowerPoint(PPT) 호환 형식으로 정리(`<use>` 인라인·`<pattern>` 정리·배경 제거)하여 반환한다."""
        stem = "output"
        if req.svg_text and req.svg_text.strip():
            source_svg = req.svg_text
            if req.filename_prefix:
                stem = _safe_stem(req.filename_prefix)
            elif req.item_id:
                try:
                    _, _, stem = _read_item_svg(req.item_id)
                except HTTPException:
                    stem = _safe_stem(req.item_id)
        elif req.item_id:
            _, raw_svg, stem = _read_item_svg(req.item_id)
            if req.layer_ids is not None:
                source_svg = build_filtered_svg(raw_svg, req.layer_ids)
            else:
                source_svg = raw_svg
            if req.filename_prefix:
                stem = _safe_stem(req.filename_prefix)
        else:
            raise HTTPException(
                status_code=400, detail="svg_text 또는 item_id 중 하나가 필요합니다."
            )

        try:
            clean_svg, stats = sanitize_svg_for_ppt(
                source_svg,
                inline_use=req.inline_use,
                flatten_patterns=req.flatten_patterns,
                remove_background=req.remove_background,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"PPT 호환 SVG 변환 실패: {exc}"
            ) from exc

        fname = f"{stem}__ppt.svg"
        encoded = urllib.parse.quote(fname)
        return Response(
            content=clean_svg.encode("utf-8"),
            media_type="image/svg+xml; charset=utf-8",
            headers={
                "Content-Disposition": f"attachment; filename=\"ppt_ready.svg\"; filename*=UTF-8''{encoded}",
                "X-PPT-Sanitize-Stats": json.dumps(stats),
            },
        )

    @app.post("/api/model/unload")
    def api_unload_model() -> dict[str, Any]:
        with active_job_lock:
            cur_id = active_job_id["current"]
            if cur_id and not jobs[cur_id].done:
                raise HTTPException(
                    status_code=409,
                    detail="변환 작업이 진행 중일 때는 모델을 언로드할 수 없습니다.",
                )
        released = svg_engine.unload()
        return {
            "released": released,
            "message": "GPU에서 모델을 해제했습니다." if released else "현재 로드된 모델이 없습니다.",
            "gpu": get_gpu_status(),
        }

    @app.post("/api/convert")
    async def api_convert(
        file: UploadFile | None = File(default=None),
        sample_name: str | None = Form(default=None),
        engine: str = Form(default="vtracer"),
        profile: str = Form(default="auto"),
        quant: str | None = Form(default=None),
        sam_chunk: int | None = Form(default=None),
        max_new_tokens: int | None = Form(default=None),
        offload_vision: bool | None = Form(default=None),
        resolution: int = Form(default=2048),
        preset: str = Form(default="cad"),
        temperature: float | None = Form(default=None),
        hybrid_guide: bool = Form(default=False),
        hybrid_strip_text: bool = Form(default=True),
        # 공통 도면 전처리 강화 옵션
        auto_crop: bool = Form(default=True),
        enhance_lines: bool = Form(default=True),
        invert_dark_bg: bool = Form(default=False),
        upscale_low_res: bool = Form(default=True),
        roi: str | None = Form(default=None),
        # VTracer 정밀 트레이싱 전용 옵션
        trace_preset: str = Form(default="cad_color"),
        trace_mode: str | None = Form(default=None),
        filter_speckle: int | None = Form(default=None),
        corner_threshold: int | None = Form(default=None),
        max_colors: int | None = Form(default=None),
        group_by_color: bool = Form(default=True),
        drop_background: bool = Form(default=False),
    ) -> JSONResponse:
        if file is None and not sample_name:
            raise HTTPException(
                status_code=400, detail="이미지 파일을 업로드하거나 샘플을 선택해 주세요."
            )
        if engine not in ("vtracer", "ai"):
            raise HTTPException(
                status_code=400, detail=f"지원하지 않는 변환 엔진입니다: {engine}"
            )

        roi_box = _parse_roi_param(roi)
        pre_opts = PreprocessOptions(
            auto_crop=auto_crop,
            enhance_lines=enhance_lines,
            invert_dark_bg=invert_dark_bg,
            upscale_low_res=upscale_low_res if engine == "vtracer" else False,
            pad_to_square=(engine == "ai"),
            roi_box=roi_box,
        )

        resolved_profile: Any = None
        warnings: list[str] = []
        eff_temp = 0.0

        if engine == "vtracer":
            if trace_preset not in TRACE_PRESETS:
                raise HTTPException(
                    status_code=400,
                    detail=f"지원하지 않는 트레이싱 프리셋입니다: {trace_preset}",
                )
            if trace_mode and trace_mode not in ("spline", "polygon", "pixel"):
                raise HTTPException(
                    status_code=400,
                    detail=f"지원하지 않는 곡선 모드입니다: {trace_mode}",
                )
        else:
            if not model_dir.exists():
                raise HTTPException(
                    status_code=400,
                    detail=f"모델 폴더({model_dir})가 없습니다. 먼저 scripts/download_model.ps1을 실행해 주세요.",
                )
            if resolution not in (1024, 2048):
                raise HTTPException(
                    status_code=400, detail="해상도는 1024 또는 2048만 지원합니다."
                )
            if preset not in TEMPERATURE_PRESETS:
                raise HTTPException(
                    status_code=400, detail=f"지원하지 않는 프리셋입니다: {preset}"
                )

            gpu = get_gpu_status()
            if not gpu.get("available"):
                raise HTTPException(status_code=400, detail="CUDA GPU를 사용할 수 없습니다.")

            resolved_profile, warnings = _resolve_profile(
                profile_name=profile,
                quant=quant if quant else None,
                sam_chunk=sam_chunk,
                max_new_tokens=max_new_tokens,
                offload_vision=offload_vision,
                gpu_info=gpu,
            )
            eff_temp = (
                float(temperature)
                if temperature is not None
                else TEMPERATURE_PRESETS[preset]
            )

        with active_job_lock:
            cur_id = active_job_id["current"]
            if cur_id and not jobs[cur_id].done:
                raise HTTPException(
                    status_code=409,
                    detail="이미 다른 이미지 변환이 진행 중입니다. 완료 또는 중단 후 다시 시도해 주세요.",
                )

            stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            if file is not None and file.filename:
                orig_name = Path(file.filename).name
                ext = Path(orig_name).suffix.lower()
                if ext not in SUPPORTED_EXTENSIONS:
                    raise HTTPException(
                        status_code=400,
                        detail=f"지원하지 않는 이미지 형식입니다: {ext}",
                    )
                stem = _safe_stem(orig_name)
                rel_id = f"gui/{stamp}_{stem}"
                out_dir = outputs_dir / rel_id
                out_dir.mkdir(parents=True, exist_ok=True)
                source_path = out_dir / f"source{ext}"
                content = await file.read()
                if not content:
                    raise HTTPException(status_code=400, detail="빈 파일입니다.")
                source_path.write_bytes(content)
            else:
                assert sample_name is not None
                source_path = _safe_resolve_under(samples_dir, sample_name)
                if not source_path.is_file():
                    raise HTTPException(
                        status_code=404, detail="선택한 샘플 파일을 찾을 수 없습니다."
                    )
                orig_name = source_path.name
                stem = _safe_stem(orig_name)
                rel_id = f"gui/{stamp}_{stem}"
                out_dir = outputs_dir / rel_id
                out_dir.mkdir(parents=True, exist_ok=True)

            job_id = uuid.uuid4().hex[:12]
            job = _JobState(job_id=job_id, image_name=orig_name, out_rel_id=rel_id)
            job.status = "running"
            jobs[job_id] = job
            active_job_id["current"] = job_id

        def _worker() -> None:
            try:
                if engine == "vtracer":
                    tp = TRACE_PRESETS[trace_preset]
                    job.push_event(
                        {
                            "stage": "started",
                            "message": f"정밀 트레이싱 시작: {orig_name} (VTracer · {tp.label})",
                            "warnings": warnings,
                        }
                    )
                    result = trace_image(
                        image_path=source_path,
                        out_dir=out_dir,
                        preset_name=trace_preset,
                        mode_override=trace_mode or None,
                        filter_speckle=filter_speckle,
                        corner_threshold=corner_threshold,
                        max_colors=max_colors,
                        group_by_color=group_by_color,
                        drop_background=drop_background,
                        preprocess_options=pre_opts,
                        on_progress=job.push_event,
                    )
                else:
                    mode_tag = "하이브리드 AI" if hybrid_guide else "AI"
                    job.push_event(
                        {
                            "stage": "started",
                            "message": (
                                f"{mode_tag} 변환 시작: {orig_name} "
                                f"(프로파일 {resolved_profile.name}, {resolved_profile.quant.upper()}, {resolution}px)"
                            ),
                            "warnings": warnings,
                        }
                    )
                    result = svg_engine.convert(
                        image_path=source_path,
                        out_dir=out_dir,
                        model_dir=model_dir,
                        profile=resolved_profile,
                        resolution=resolution,
                        temperature=eff_temp,
                        preprocess_options=pre_opts,
                        hybrid_guide=hybrid_guide,
                        hybrid_strip_text=hybrid_strip_text,
                        cancel_event=job.cancel_event,
                        on_progress=job.push_event,
                    )

                # 업로드 파일의 원본 파일명(source.png 대신 실제 이름)을 run.json에 보존
                result["orig_filename"] = orig_name
                run_json_file = out_dir / "run.json"
                if run_json_file.is_file():
                    run_json_file.write_text(
                        json.dumps(result, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )

                encoded_rel = "/".join(
                    urllib.parse.quote(part) for part in rel_id.split("/")
                )
                enriched = {
                    **result,
                    "id": rel_id,
                    "name": orig_name,
                    "input_url": f"/api/outputs/{encoded_rel}/input.png",
                    "svg_url": f"/api/outputs/{encoded_rel}/output.svg"
                    if (out_dir / "output.svg").is_file()
                    else None,
                    "raw_url": f"/api/outputs/{encoded_rel}/raw.txt"
                    if (out_dir / "raw.txt").is_file()
                    else None,
                    "compare_url": f"/api/outputs/{encoded_rel}/compare.html"
                    if (out_dir / "compare.html").is_file()
                    else None,
                }
                status = result.get("status", "error")
                if status == "ok":
                    dur = _format_duration(float(result.get("seconds") or 0.0))
                    if engine == "vtracer":
                        msg = (
                            f"정밀 트레이싱 완료 ({result.get('path_count', 0):,}개 패스 · "
                            f"{result.get('layer_count', 0)}개 레이어, 소요 {dur})"
                        )
                    else:
                        msg = (
                            f"SVG 변환 완료 ({result['new_tokens']:,} 토큰, "
                            f"소요 {dur}, {result['tokens_per_sec']} tok/s)"
                        )
                else:
                    msg = result.get("error") or f"변환 종료 (상태: {status})"
                job.finish(status=status, result=enriched, message=msg)
            except Exception as exc:
                job.finish(status="error", result=None, message=f"실행 오류: {exc}")
            finally:
                with active_job_lock:
                    if active_job_id["current"] == job_id:
                        active_job_id["current"] = None

        thread = threading.Thread(target=_worker, name=f"svg-job-{job_id}", daemon=True)
        thread.start()

        return JSONResponse(
            {
                "job_id": job_id,
                "out_id": rel_id,
                "image_name": orig_name,
                "engine": engine,
                "profile": resolved_profile.name if resolved_profile else "VTracer",
                "warnings": warnings,
            }
        )

    @app.get("/api/jobs/{job_id}/events")
    async def api_job_events(job_id: str) -> StreamingResponse:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="해당 작업을 찾을 수 없습니다.")

        async def _event_stream():
            cursor = 0
            while True:
                batch: list[dict[str, Any]] = []
                is_done = False
                with job.cond:
                    if cursor < len(job.events):
                        batch = job.events[cursor:]
                        cursor = len(job.events)
                    is_done = job.done

                for ev in batch:
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

                if is_done and cursor >= len(job.events):
                    break

                await asyncio.sleep(0.2)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/jobs/{job_id}/cancel")
    def api_job_cancel(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="해당 작업을 찾을 수 없습니다.")
        job.cancel_event.set()
        job.push_event(
            {
                "stage": "cancelling",
                "message": "중단 요청됨 — 현재 토큰 생성 직후 안전하게 종료합니다...",
            }
        )
        return {"job_id": job_id, "cancelling": True}

    return app


def main(argv: list[str] | None = None) -> int:
    """GUI 서버를 실행한다."""
    _configure_utf8_console()
    parser = argparse.ArgumentParser(
        prog="svg-make-gui",
        description="Unlimited-SVG 로컬 웹 스튜디오 GUI 서버를 시작합니다.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="바인드 주소 (기본값: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="포트 번호 (기본값: 7860)")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="작업 루트 디렉터리 (models/, samples/, outputs/ 위치)",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="서버 시작 시 기본 브라우저를 자동으로 열지 않음",
    )
    args = parser.parse_args(argv)

    import uvicorn

    url = f"http://{args.host}:{args.port}"
    print("=== Unlimited-SVG Studio GUI 서버 시작 ===")
    print(f"접속 주소: {url}")
    print("종료하려면 이 창에서 Ctrl+C를 누르세요.\n")

    if not args.no_open:
        threading.Timer(2.5, lambda: webbrowser.open(url)).start()

    app = create_app(workspace_dir=args.workspace)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
