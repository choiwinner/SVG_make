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
from svg_make.preprocess import prepare_image
from svg_make.profiles import Profile, estimate_memory_gb, select_profile


def _make_cancel_stopping_criteria(cancel_event: threading.Event) -> Any:
    """추론 시점에만 transformers를 지연 임포트하여 GUI 서버 기동 속도를 높인다."""
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _CancelStoppingCriteria(StoppingCriteria):
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            return cancel_event.is_set()

    return StoppingCriteriaList([_CancelStoppingCriteria()])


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

    profile, warnings = select_profile(total_gb=total_gb, free_gb=free_gb)
    return {
        "available": True,
        "gpu_name": props.name,
        "compute_cap": list(torch.cuda.get_device_capability(0)),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "total_gb": round(total_gb, 2),
        "free_gb": round(free_gb, 2),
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
            input_png = prepare_image(
                image_path, out_dir / "input.png", resolution=resolution
            )

            self._ensure_loaded(model_dir, profile, on_progress=on_progress)

            if cancel.is_set():
                raise InterruptedError("변환 시작 전 사용자에 의해 취소되었습니다.")

            if profile.offload_vision:
                ensure_vision_on_gpu(self._model)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            if on_progress:
                on_progress(
                    {
                        "stage": "prefill",
                        "message": "비전 인코더(SAM + CLIP) 분석 중...",
                    }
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
                stopping_criteria=_make_cancel_stopping_criteria(cancel),
            )

            status = "running"
            error_msg: str | None = None
            raw_output = ""
            t0 = time.perf_counter()

            try:
                with TemporaryDirectory() as tmpdir:
                    with torch.inference_mode():
                        raw_output = self._model.infer(
                            self._tokenizer,
                            prompt="<image> SVG:",
                            image_file=str(input_png),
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

            if cancel.is_set() and status not in ("oom",):
                status = "cancelled"
                error_msg = "사용자에 의해 변환이 중단되었습니다. 부분 출력이 raw.txt에 보존됩니다."
            elif status not in ("oom", "error"):
                if raw_output and raw_path.stat().st_size == 0:
                    raw_path.write_text(raw_output, encoding="utf-8")
                text_for_parse = (
                    raw_output if raw_output else raw_path.read_text(encoding="utf-8")
                )
                svg_text, status, error_msg = extract_and_validate_svg(text_for_parse)
                if status == "ok" and svg_text is not None:
                    svg_path.write_text(svg_text, encoding="utf-8")
                    write_compare_html(
                        out_dir, title=f"{image_path.name} → SVG 비교"
                    )

            sysmem_warning = (peak_reserved_gb / max(total_gb, 1e-6)) > 0.95

            run_meta: dict[str, Any] = {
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
