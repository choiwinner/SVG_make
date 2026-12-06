"""GUI 및 배치 실행을 위한 모델 캐시 유지형 공용 추론 엔진."""

from __future__ import annotations

import gc
import json
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

from svg_make.postprocess import extract_and_validate_svg, write_compare_html
from svg_make.preprocess import PreprocessOptions, prepare_image_with_meta
from svg_make.profiles import Profile, estimate_memory_gb, select_profile


def _make_stopping_criteria(
    cancel_event: threading.Event,
    *,
    on_loop_detected: Callable[[int, int], None] | None = None,
) -> tuple[Any, Any]:
    """사용자 취소 및 반복 루프 조기 중단 StoppingCriteriaList를 지연 생성한다."""
    from transformers import StoppingCriteria, StoppingCriteriaList

    from svg_make.generation import RepetitionLoopStoppingCriteria

    class _CancelStoppingCriteria(StoppingCriteria):
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            return cancel_event.is_set()

    loop_guard = RepetitionLoopStoppingCriteria(
        min_window=160,
        max_period=24,
        check_every=8,
        on_detected=on_loop_detected,
    )
    return StoppingCriteriaList([_CancelStoppingCriteria(), loop_guard]), loop_guard


def _make_callback_streamer(
    tokenizer: Any,
    output_path: str | Path,
    *,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    emit_interval_sec: float = 0.25,
) -> Any:
    """UTF-8 파일 기록과 동시에 진행 콜백을 호출하는 스트리머를 지연 생성한다."""
    from svg_make.generation import Utf8FileStreamer

    class _CallbackUtf8Streamer(Utf8FileStreamer):
        def __init__(self) -> None:
            super().__init__(tokenizer, output_path, log_every=500)
            self._on_progress = on_progress
            self._emit_interval_sec = emit_interval_sec
            self._last_emit = 0.0
            self._chunks: list[str] = []

        def put(self, value: Any) -> None:
            super().put(value)
            if self._on_progress is None or self.next_tokens_are_prompt:
                return
            now = time.perf_counter()
            if now - self._last_emit >= self._emit_interval_sec:
                self._last_emit = now
                decode_elapsed = max(
                    now - (self.first_token_time or self.start_time), 1e-6
                )
                tps = self.generated_tokens / decode_elapsed
                self._on_progress(
                    {
                        "stage": "generating",
                        "message": f"SVG 코드 생성 중 ({self.generated_tokens:,} 토큰, {tps:.1f} tok/s)",
                        "tokens": self.generated_tokens,
                        "tokens_per_sec": round(tps, 2),
                        "elapsed": round(now - self.start_time, 1),
                        "preview_tail": "".join(self._chunks)[-800:],
                    }
                )

        def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
            if text:
                self._chunks.append(text)
                if len(self._chunks) > 400:
                    self._chunks = ["".join(self._chunks)[-2000:]]
            super().on_finalized_text(text, stream_end=stream_end)

    return _CallbackUtf8Streamer()


def get_gpu_status() -> dict[str, Any]:
    """현재 GPU 정보, 실시간 VRAM 사용량, 추천 프로파일을 반환한다."""
    import torch

    if not torch.cuda.is_available():
        return {
            "available": False,
            "gpu_name": "CUDA GPU 없음",
            "compute_cap": None,
            "bf16_supported": False,
            "total_gb": 0.0,
            "free_gb": 0.0,
            "effective_free_gb": 0.0,
            "allocated_gb": 0.0,
            "reserved_gb": 0.0,
            "recommended_profile": None,
            "warnings": ["CUDA GPU를 찾을 수 없습니다."],
        }

    props = torch.cuda.get_device_properties(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    total_gb = total_bytes / (1024**3)
    free_gb = free_bytes / (1024**3)
    alloc_gb = torch.cuda.memory_allocated(0) / (1024**3)
    reserved_gb = torch.cuda.memory_reserved(0) / (1024**3)
    # 이미 이 프로세스가 모델 캐시로 점유 중인 reserved VRAM은 재사용/교체 해제 대상이므로
    # 프로파일 자동 선택용 실효 여유 VRAM에 합산한다.
    effective_free_gb = min(total_gb, free_gb + reserved_gb)

    profile, warnings = select_profile(total_gb=total_gb, free_gb=effective_free_gb)
    return {
        "available": True,
        "gpu_name": props.name,
        "compute_cap": list(torch.cuda.get_device_capability(0)),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "total_gb": round(total_gb, 2),
        "free_gb": round(free_gb, 2),
        "effective_free_gb": round(effective_free_gb, 2),
        "allocated_gb": round(alloc_gb, 2),
        "reserved_gb": round(reserved_gb, 2),
        "recommended_profile": {
            "name": profile.name,
            "quant": profile.quant,
            "offload_vision": profile.offload_vision,
            "sam_chunk": profile.sam_chunk,
            "max_new_tokens": profile.max_new_tokens,
            "estimate": estimate_memory_gb(profile, resolution=2048),
        },
        "warnings": warnings,
    }


class SvgEngine:
    """단일 GPU에서 모델을 캐시하며 안전하게 순차 추론을 수행하는 엔진."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._loaded_key: tuple[str, str, int, bool] | None = None
        self._offload_handle: Any = None
        self._gen_state: dict[str, Any] = {}

    @property
    def loaded_info(self) -> dict[str, Any] | None:
        """현재 GPU에 로드된 모델 설정 정보를 반환한다."""
        if self._loaded_key is None or self._model is None:
            return None
        model_dir, quant, sam_chunk, offload_vision = self._loaded_key
        return {
            "model_dir": model_dir,
            "quant": quant,
            "sam_chunk": sam_chunk,
            "offload_vision": offload_vision,
        }

    def unload(self) -> bool:
        """로드된 모델을 GPU에서 해제하고 VRAM을 비운다."""
        import torch

        with self._lock:
            if self._model is None:
                return False
            if self._offload_handle is not None:
                try:
                    self._offload_handle.remove()
                except Exception:
                    pass
                self._offload_handle = None
            del self._model
            del self._tokenizer
            self._model = None
            self._tokenizer = None
            self._loaded_key = None
            self._gen_state = {}
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return True

    def _ensure_loaded(
        self,
        model_dir: Path,
        profile: Profile,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """요청된 설정과 동일한 모델이 이미 로드되어 있으면 재사용하고, 아니면 새로 로드한다."""
        import torch

        from svg_make.loader import inspect_quantization, load_model
        from svg_make.patches import (
            install_sam_chunked_attention,
            install_vision_offload,
        )

        target_key = (
            str(model_dir.resolve()),
            profile.quant,
            profile.sam_chunk,
            profile.offload_vision,
        )

        # 동일 모델·양자화이고 sam_chunk/offload만 바뀐 경우 가중치 재로드 없이 패치만 갱신
        if (
            self._model is not None
            and self._loaded_key is not None
            and self._loaded_key[0] == target_key[0]
            and self._loaded_key[1] == target_key[1]
        ):
            if self._loaded_key[2] != target_key[2]:
                install_sam_chunked_attention(self._model, chunk=profile.sam_chunk)
            if self._loaded_key[3] != target_key[3]:
                if self._offload_handle is not None:
                    self._offload_handle.remove()
                    self._offload_handle = None
                if profile.offload_vision:
                    self._offload_handle = install_vision_offload(self._model)
            self._loaded_key = target_key
            return

        # 다른 양자화나 다른 모델 경로면 기존 모델 해제 후 로드
        if self._model is not None:
            if self._offload_handle is not None:
                self._offload_handle.remove()
                self._offload_handle = None
            del self._model
            del self._tokenizer
            self._model = None
            self._tokenizer = None
            self._loaded_key = None
            gc.collect()
            torch.cuda.empty_cache()

        if on_progress:
            on_progress(
                {
                    "stage": "loading",
                    "message": f"모델 로드 중 ({profile.quant.upper()} 양자화, 최초 10~20초 소요)...",
                }
            )

        t0 = time.perf_counter()
        tokenizer, model = load_model(model_dir, quant=profile.quant)
        patched = install_sam_chunked_attention(model, chunk=profile.sam_chunk)
        offload_handle = (
            install_vision_offload(model) if profile.offload_vision else None
        )
        q_info = inspect_quantization(model)

        self._gen_state = {
            "max_new_tokens": profile.max_new_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "streamer": None,
            "stopping_criteria": None,
            "kv_cache_chunk_size": 1024 if profile.name == "P6" else 2048,
        }
        self._wrap_generate_with_cancel(model)

        self._tokenizer = tokenizer
        self._model = model
        self._offload_handle = offload_handle
        self._loaded_key = target_key

        if on_progress:
            on_progress(
                {
                    "stage": "loaded",
                    "message": (
                        f"모델 로드 완료 ({time.perf_counter() - t0:.1f}초 · "
                        f"4bit {q_info['linear_4bit_count']} / 8bit {q_info['linear_8bit_count']} · "
                        f"SAM 패치 {patched}개)"
                    ),
                }
            )

    def _wrap_generate_with_cancel(self, model: Any) -> None:
        """기존 wrap_generate에 취소용 stopping_criteria 주입을 덧붙인다."""
        from svg_make.generation import wrap_generate

        wrap_generate(model, self._gen_state)
        wrapped = model.generate

        def generate_with_cancel(*args: Any, **kwargs: Any) -> Any:
            criteria = self._gen_state.get("stopping_criteria")
            if criteria is not None:
                kwargs["stopping_criteria"] = criteria
            return wrapped(*args, **kwargs)

        model.generate = generate_with_cancel

    def convert(
        self,
        *,
        image_path: Path,
        out_dir: Path,
        model_dir: Path,
        profile: Profile,
        resolution: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
        preprocess_options: PreprocessOptions | None = None,
        hybrid_guide: bool = False,
        hybrid_strip_text: bool = True,
        cancel_event: threading.Event | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """단일 이미지를 SVG로 변환하고 결과 메타데이터(run.json 내용)를 반환한다."""
        import bitsandbytes as bnb
        import torch
        import transformers

        from svg_make.patches import ensure_vision_on_gpu

        cancel = cancel_event or threading.Event()
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_path = out_dir / "raw.txt"
        svg_path = out_dir / "output.svg"
        run_json_path = out_dir / "run.json"

        with self._lock:
            if on_progress:
                on_progress(
                    {
                        "stage": "preprocess",
                        "message": f"이미지 전처리 중 ({resolution}×{resolution} 패딩)...",
                    }
                )
            base_pre = preprocess_options or PreprocessOptions()
            hybrid_cropped_rgb: Any = None
            hybrid_pad_layout: Any = None
            hybrid_cond_img: Any = None

            if hybrid_guide:
                from PIL import Image as PilImage

                from svg_make.hybrid import (
                    pad_image_exact,
                    prepare_hybrid_ai_conditioning_image,
                )

                crop_pre = PreprocessOptions(
                    auto_crop=base_pre.auto_crop,
                    enhance_lines=False,
                    invert_dark_bg=base_pre.invert_dark_bg,
                    upscale_low_res=False,
                    pad_to_square=False,
                    crop_tolerance=base_pre.crop_tolerance,
                    crop_margin_ratio=base_pre.crop_margin_ratio,
                    crop_min_margin_px=base_pre.crop_min_margin_px,
                    roi_box=base_pre.roi_box,
                )
                with TemporaryDirectory() as pre_tmp:
                    cropped_tmp, pre_meta = prepare_image_with_meta(
                        image_path,
                        Path(pre_tmp) / "cropped.png",
                        resolution=resolution,
                        options=crop_pre,
                    )
                    with PilImage.open(cropped_tmp) as cim:
                        hybrid_cropped_rgb = cim.convert("RGB").copy()

                padded_orig, hybrid_pad_layout = pad_image_exact(
                    hybrid_cropped_rgb, resolution
                )
                input_png = out_dir / "input.png"
                padded_orig.save(input_png, format="PNG")
                hybrid_cond_img, _ = prepare_hybrid_ai_conditioning_image(
                    hybrid_cropped_rgb, resolution
                )
                pre_meta["pad_to_square"] = True
                pre_meta["hybrid_guide"] = True
                pre_meta["cel_shaded"] = True
                pre_meta["final_size"] = [resolution, resolution]
            else:
                # 사진 프리셋(temperature > 0)에서는 UnsharpMask 선명화가 표면 노이즈를 증폭시키므로 비활성화한다.
                eff_enhance = base_pre.enhance_lines and (temperature <= 0.0)
                ai_pre = PreprocessOptions(
                    auto_crop=base_pre.auto_crop,
                    enhance_lines=eff_enhance,
                    invert_dark_bg=base_pre.invert_dark_bg,
                    upscale_low_res=False,
                    pad_to_square=True,
                    crop_tolerance=base_pre.crop_tolerance,
                    crop_margin_ratio=base_pre.crop_margin_ratio,
                    crop_min_margin_px=base_pre.crop_min_margin_px,
                    roi_box=base_pre.roi_box,
                )
                input_png, pre_meta = prepare_image_with_meta(
                    image_path, out_dir / "input.png", resolution=resolution, options=ai_pre
                )

            self._ensure_loaded(model_dir, profile, on_progress=on_progress)

            if cancel.is_set():
                raise InterruptedError("변환 시작 전 사용자에 의해 취소되었습니다.")

            # 6GB/8GB GPU에서 2회차 실행 시 비전 타워를 GPU로 올리기 전에 캐시를 먼저 비운다.
            gc.collect()
            torch.cuda.empty_cache()
            if profile.offload_vision:
                ensure_vision_on_gpu(self._model)
            torch.cuda.reset_peak_memory_stats()

            if on_progress:
                on_progress(
                    {
                        "stage": "prefill",
                        "message": "비전 인코더(SAM + CLIP) 분석 중...",
                    }
                )

            def _on_loop(period: int, repeats: int) -> None:
                if on_progress:
                    on_progress(
                        {
                            "stage": "generating",
                            "message": (
                                f"동일 토큰 반복 루프 감지(주기 {period}×{repeats}회) — 안전 중단 중..."
                            ),
                        }
                    )

            criteria, loop_guard = _make_stopping_criteria(
                cancel, on_loop_detected=_on_loop
            )
            streamer = _make_callback_streamer(
                self._tokenizer,
                raw_path,
                on_progress=on_progress,
            )
            self._gen_state.update(
                max_new_tokens=profile.max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                streamer=streamer,
                stopping_criteria=criteria,
                kv_cache_chunk_size=1024 if profile.name == "P6" else 2048,
            )

            status = "running"
            error_msg: str | None = None
            raw_output = ""
            t0 = time.perf_counter()

            try:
                with TemporaryDirectory() as tmpdir:
                    infer_image_path = input_png
                    if hybrid_cond_img is not None:
                        infer_image_path = Path(tmpdir) / "hybrid_ai_input.png"
                        hybrid_cond_img.save(infer_image_path, format="PNG")
                    with torch.inference_mode():
                        raw_output = self._model.infer(
                            self._tokenizer,
                            prompt="<image> SVG:",
                            image_file=str(infer_image_path),
                            output_path=tmpdir,
                            base_size=resolution,
                            image_size=resolution,
                            crop_mode=False,
                            eval_mode=True,
                        )
            except torch.cuda.OutOfMemoryError as exc:
                status = "oom"
                error_msg = (
                    "GPU VRAM이 부족하여 중단되었습니다. 한 단계 낮은 프로파일이나 "
                    "더 작은 SAM 청크 / 최대 토큰 수를 선택해 주세요. "
                    f"(원인: {exc})"
                )
            except Exception as exc:
                status = "error"
                error_msg = str(exc)
            finally:
                streamer.close()

            elapsed = time.perf_counter() - t0
            torch.cuda.synchronize()
            peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
            peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024**3)
            _, total_bytes = torch.cuda.mem_get_info(0)
            total_gb = total_bytes / (1024**3)
            gpu_name = torch.cuda.get_device_properties(0).name

            new_tokens = streamer.generated_tokens
            if streamer.first_token_time is not None:
                decode_sec = max((t0 + elapsed) - streamer.first_token_time, 1e-6)
                tokens_per_sec = new_tokens / decode_sec
            else:
                tokens_per_sec = 0.0

            hybrid_meta: dict[str, Any] | None = None
            if cancel.is_set() and status not in ("oom",):
                status = "cancelled"
                error_msg = "사용자에 의해 변환이 중단되었습니다. 부분 출력이 raw.txt에 보존됩니다."
            elif loop_guard.triggered and status not in ("oom", "error"):
                status = "repetition_loop"
                error_msg = (
                    f"AI 생성 중 동일 패턴(주기 {loop_guard.period}토큰 × {loop_guard.repeats}회) 반복 루프가 "
                    "감지되어 자동 중단했습니다. 실사 사진이나 복잡한 이미지에서는 AI '사진 · 일러스트 (Temp 0.6)' "
                    "또는 VTracer 'PPT 기술 일러스트' 프리셋을 사용해 주세요."
                )
            elif status not in ("oom", "error"):
                if raw_output and raw_path.stat().st_size == 0:
                    raw_path.write_text(raw_output, encoding="utf-8")
                text_for_parse = (
                    raw_output if raw_output else raw_path.read_text(encoding="utf-8")
                )
                svg_text, status, error_msg = extract_and_validate_svg(text_for_parse)
                if status == "ok" and svg_text is not None:
                    if hybrid_guide and hybrid_cropped_rgb is not None and hybrid_pad_layout is not None:
                        from svg_make.hybrid import compose_hybrid_svg

                        if on_progress:
                            on_progress(
                                {
                                    "stage": "generating",
                                    "message": "정밀 실루엣 클리핑 및 2단계 외곽선 하이브리드 합성 중...",
                                }
                            )
                        svg_text, hybrid_meta = compose_hybrid_svg(
                            svg_text,
                            hybrid_cropped_rgb,
                            hybrid_pad_layout,
                            clip_to_silhouette=True,
                            strip_ai_text=hybrid_strip_text,
                            add_precision_lineart=True,
                        )
                    svg_path.write_text(svg_text, encoding="utf-8")
                    write_compare_html(
                        out_dir, title=f"{image_path.name} → SVG 비교"
                    )

            sysmem_warning = (peak_reserved_gb / max(total_gb, 1e-6)) > 0.95

            run_meta: dict[str, Any] = {
                "engine": "ai",
                "hybrid_guide": bool(hybrid_guide),
                "hybrid": hybrid_meta,
                "input_image": str(image_path),
                "output_dir": str(out_dir),
                "profile": profile.name,
                "quant": profile.quant,
                "sam_chunk": profile.sam_chunk,
                "offload_vision": profile.offload_vision,
                "resolution": resolution,
                "temperature": temperature,
                "new_tokens": new_tokens,
                "seconds": round(elapsed, 2),
                "tokens_per_sec": round(tokens_per_sec, 2),
                "peak_alloc_gb": round(peak_alloc_gb, 3),
                "peak_reserved_gb": round(peak_reserved_gb, 3),
                "total_vram_gb": round(total_gb, 3),
                "sysmem_warning": sysmem_warning,
                "preprocess": pre_meta,
                "status": status,
                "error": error_msg,
                "gpu_name": gpu_name,
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "bitsandbytes": bnb.__version__,
            }
            run_json_path.write_text(
                json.dumps(run_meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            gc.collect()
            torch.cuda.empty_cache()
            return run_meta
