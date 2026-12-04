"""Unlimited-SVG Windows 네이티브 추론 CLI 진입점."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from svg_make.generation import TEMPERATURE_PRESETS, Utf8FileStreamer, wrap_generate
from svg_make.layers import save_split_layers
from svg_make.postprocess import extract_and_validate_svg, write_compare_html
from svg_make.preprocess import prepare_image
from svg_make.profiles import (
    PROFILES,
    Profile,
    apply_overrides,
    estimate_memory_gb,
    select_profile,
)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _configure_utf8_console() -> None:
    """한국어 Windows 콘솔(cp949)에서 유니코드 출력 오류를 방지한다."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def _collect_images(input_path: Path) -> list[Path]:
    """단일 이미지 파일 또는 디렉터리 내 지원 이미지 목록을 반환한다."""
    if not input_path.exists():
        raise FileNotFoundError(f"입력 경로를 찾을 수 없습니다: {input_path}")
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        images = sorted(
            p
            for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not images:
            raise FileNotFoundError(
                f"디렉터리에 지원하는 이미지 파일이 없습니다: {input_path}"
            )
        return images
    raise ValueError(f"처리할 수 없는 경로입니다: {input_path}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="svg-make",
        description="baidu/Unlimited-SVG 모델을 Windows GPU 환경에서 실행하여 이미지를 SVG로 변환합니다.",
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="변환할 단일 이미지 파일 또는 이미지가 들어 있는 폴더 경로",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs"),
        help="결과 저장 루트 디렉터리 (기본값: outputs)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/Unlimited-SVG"),
        help="로컬 모델 디렉터리 경로 (기본값: models/Unlimited-SVG)",
    )
    parser.add_argument(
        "--profile",
        choices=("auto", "P6", "P8", "P10", "P12"),
        default="auto",
        help="VRAM 프로파일 선택 (기본값: auto)",
    )
    parser.add_argument(
        "--quant",
        choices=("nf4", "int8", "bf16"),
        default=None,
        help="프로파일의 양자화 방식을 강제로 덮어쓰기",
    )
    parser.add_argument(
        "--sam-chunk",
        type=int,
        default=None,
        help="SAM global attention 쿼리 청크 행 수 덮어쓰기",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="최대 생성 토큰 수 덮어쓰기 (기본값: 30000)",
    )
    parser.add_argument(
        "--no-offload-vision",
        action="store_true",
        help="비전 인코더의 CPU 오프로드를 비활성화",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        choices=(2048, 1024),
        default=2048,
        help="입력 패딩 해상도 (기본값: 2048, 1024는 빠른 테스트용)",
    )
    parser.add_argument(
        "--preset",
        choices=("cad", "chart", "diagram", "photo"),
        default="cad",
        help="이미지 유형별 temperature 프리셋 (cad/chart/diagram=0.0, photo=0.6)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="샘플링 temperature 직접 지정 (지정 시 --preset보다 우선)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="샘플링 top_p 값 (temperature > 0일 때만 사용, 기본값: 1.0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="모델을 로드하지 않고 GPU 정보, 선택된 프로파일, 예상 VRAM만 출력",
    )
    parser.add_argument(
        "--split-layers",
        action="store_true",
        help="생성된 SVG의 최상위 레이어(<g id=...>)를 outputs/<stem>/layers/에 개별 SVG로 추가 저장",
    )
    return parser


def _print_dry_run(
    gpu_name: str,
    total_gb: float,
    free_gb: float,
    profile: Profile,
    warnings: list[str],
    resolution: int,
    temperature: float,
    images: list[Path],
) -> None:
    mem = estimate_memory_gb(profile, resolution=resolution)
    print("=== Unlimited-SVG 실행 계획 (Dry Run) ===")
    print(f"GPU            : {gpu_name}")
    print(f"VRAM (전체/여유): {total_gb:.2f} GB / {free_gb:.2f} GB")
    print(
        f"선택된 프로파일 : {profile.name} "
        f"(quant={profile.quant}, offload_vision={profile.offload_vision}, "
        f"sam_chunk={profile.sam_chunk}, max_new_tokens={profile.max_new_tokens})"
    )
    print(f"입력 해상도     : {resolution}x{resolution} | temperature={temperature}")
    print(f"대상 이미지 수  : {len(images)}장")
    print("\n--- 예상 VRAM 사용량 (GB) ---")
    print(f"  CUDA 컨텍스트    : {mem['cuda_context_gb']:.2f}")
    print(f"  LM 가중치        : {mem['lm_weights_gb']:.2f}")
    print(f"  비전 타워 가중치 : {mem['vision_gb']:.2f}")
    print(f"  SAM 청크 피크    : {mem['sam_peak_gb']:.2f}")
    print(f"  KV 캐시 상한     : {mem['kv_gb']:.2f}")
    print(f"  Prefill 예상 피크: {mem['prefill_peak_gb']:.2f} GB")
    print(f"  Decode  예상 피크: {mem['decode_peak_gb']:.2f} GB")
    for w in warnings:
        print(f"[경고] {w}")


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_console()
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        images = _collect_images(args.input_path)
    except Exception as exc:
        print(f"[오류] {exc}", file=sys.stderr)
        return 1

    import torch

    if not torch.cuda.is_available():
        print(
            "[오류] CUDA GPU를 사용할 수 없습니다. "
            "scripts/check_env.py로 PyTorch CUDA 설치 상태를 확인하세요.",
            file=sys.stderr,
        )
        return 1

    props = torch.cuda.get_device_properties(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    total_gb = total_bytes / (1024**3)
    free_gb = free_bytes / (1024**3)
    gpu_name = props.name

    warnings: list[str] = []
    if args.profile == "auto":
        profile, select_warnings = select_profile(total_gb=total_gb, free_gb=free_gb)
        warnings.extend(select_warnings)
    else:
        profile = PROFILES[args.profile]

    offload_override = False if args.no_offload_vision else None
    profile = apply_overrides(
        profile,
        quant=args.quant,
        sam_chunk=args.sam_chunk,
        max_new_tokens=args.max_new_tokens,
        offload_vision=offload_override,
    )

    if args.resolution == 1024:
        warnings.append(
            "해상도 1024 모드는 품질 미검증 상태이며 빠른 테스트 용도로만 권장됩니다."
        )

    temperature = (
        args.temperature
        if args.temperature is not None
        else TEMPERATURE_PRESETS[args.preset]
    )

    if args.dry_run:
        _print_dry_run(
            gpu_name=gpu_name,
            total_gb=total_gb,
            free_gb=free_gb,
            profile=profile,
            warnings=warnings,
            resolution=args.resolution,
            temperature=temperature,
            images=images,
        )
        return 0

    for w in warnings:
        print(f"[경고] {w}")

    if not args.model_dir.exists():
        print(
            f"[오류] 모델 디렉터리가 없습니다: {args.model_dir}\n"
            "먼저 scripts/download_model.ps1을 실행해 모델을 다운로드하세요.",
            file=sys.stderr,
        )
        return 1

    import bitsandbytes as bnb
    import transformers

    from svg_make.loader import inspect_quantization, load_model
    from svg_make.patches import (
        ensure_vision_on_gpu,
        install_sam_chunked_attention,
        install_vision_offload,
    )

    print(
        f"=== 모델 로드 시작 ({args.model_dir}) ===\n"
        f"GPU={gpu_name} ({total_gb:.2f}GB, 여유 {free_gb:.2f}GB) | "
        f"프로파일={profile.name} (quant={profile.quant}, sam_chunk={profile.sam_chunk}, "
        f"offload_vision={profile.offload_vision}, max_new_tokens={profile.max_new_tokens})"
    )
    load_start = time.perf_counter()
    tokenizer, model = load_model(args.model_dir, quant=profile.quant)
    patched = install_sam_chunked_attention(model, chunk=profile.sam_chunk)
    if profile.offload_vision:
        install_vision_offload(model)

    q_info = inspect_quantization(model)
    print(
        f"모델 로드 완료 ({time.perf_counter() - load_start:.1f}초) | "
        f"4bit={q_info['linear_4bit_count']}, 8bit={q_info['linear_8bit_count']}, "
        f"SAM 패치={patched}개 | "
        f"초기 VRAM={torch.cuda.memory_allocated() / (1024**3):.2f}GB"
    )

    gen_state: dict[str, Any] = {
        "max_new_tokens": profile.max_new_tokens,
        "temperature": temperature,
        "top_p": args.top_p,
        "streamer": None,
    }
    wrap_generate(model, gen_state)

    any_failed = False

    for idx, img_path in enumerate(images, start=1):
        out_dir = args.out / img_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        input_png = prepare_image(
            img_path, out_dir / "input.png", resolution=args.resolution
        )
        raw_path = out_dir / "raw.txt"
        svg_path = out_dir / "output.svg"
        run_json_path = out_dir / "run.json"

        print(f"\n[{idx}/{len(images)}] 처리 시작: {img_path} -> {out_dir}")

        if profile.offload_vision:
            ensure_vision_on_gpu(model)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        streamer = Utf8FileStreamer(tokenizer, raw_path, log_every=500)
        gen_state["streamer"] = streamer

        status = "error"
        error_msg: str | None = None
        raw_output = ""
        t0 = time.perf_counter()
        interrupted = False

        try:
            with TemporaryDirectory() as tmpdir:
                with torch.inference_mode():
                    raw_output = model.infer(
                        tokenizer,
                        prompt="<image> SVG:",
                        image_file=str(input_png),
                        output_path=tmpdir,
                        base_size=args.resolution,
                        image_size=args.resolution,
                        crop_mode=False,
                        eval_mode=True,
                    )
        except torch.cuda.OutOfMemoryError as exc:
            status = "oom"
            error_msg = str(exc)
            any_failed = True
            print(
                f"[OOM 오류] VRAM이 부족하여 생성이 중단되었습니다. 부분 결과가 {raw_path}에 보존됩니다.\n"
                "해결 방법: 한 단계 낮은 프로파일(--profile)을 선택하거나 "
                "--max-new-tokens 또는 --sam-chunk 값을 줄여 다시 시도하세요.",
                file=sys.stderr,
            )
        except KeyboardInterrupt:
            status = "interrupted"
            error_msg = "사용자에 의해 중단되었습니다."
            interrupted = True
            print(
                f"\n[중단] 사용자 요청으로 중단합니다. 부분 결과가 {raw_path}에 보존됩니다.",
                file=sys.stderr,
            )
        finally:
            streamer.close()

        elapsed = time.perf_counter() - t0
        torch.cuda.synchronize()
        peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
        peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024**3)
        new_tokens = streamer.generated_tokens
        if streamer.first_token_time is not None:
            decode_sec = max((t0 + elapsed) - streamer.first_token_time, 1e-6)
            tokens_per_sec = new_tokens / decode_sec
        else:
            tokens_per_sec = 0.0

        if status not in ("oom", "interrupted"):
            # 정상 종료 시 스트리머 파일이 비어 있으면 반환값으로 보강
            if raw_output and raw_path.stat().st_size == 0:
                raw_path.write_text(raw_output, encoding="utf-8")
            text_for_parse = (
                raw_output if raw_output else raw_path.read_text(encoding="utf-8")
            )
            svg_text, status, error_msg = extract_and_validate_svg(text_for_parse)
            if status == "ok" and svg_text is not None:
                svg_path.write_text(svg_text, encoding="utf-8")
                write_compare_html(out_dir, title=f"{img_path.name} → SVG 비교")
                if args.split_layers:
                    saved_layers = save_split_layers(svg_text, out_dir / "layers")
                    print(
                        f"  [레이어 분리] {len(saved_layers)}개 레이어 저장됨: {out_dir / 'layers'}"
                    )
                print(
                    f"[완료] SVG 저장됨: {svg_path} "
                    f"({new_tokens:,} 토큰, {elapsed:.1f}초, {tokens_per_sec:.1f} tok/s)"
                )
            else:
                any_failed = True
                print(
                    f"[주의] SVG 추출 상태={status}: {error_msg} (원본 텍스트: {raw_path})"
                )

        if peak_reserved_gb / max(total_gb, 1e-6) > 0.95:
            print(
                f"[경고] 예약 피크 VRAM({peak_reserved_gb:.2f}GB)이 전체 VRAM({total_gb:.2f}GB)의 "
                "95%를 초과했습니다. Windows Sysmem Fallback이 발생했을 수 있습니다."
            )

        run_meta: dict[str, Any] = {
            "input_image": str(img_path),
            "profile": profile.name,
            "quant": profile.quant,
            "sam_chunk": profile.sam_chunk,
            "offload_vision": profile.offload_vision,
            "resolution": args.resolution,
            "temperature": temperature,
            "new_tokens": new_tokens,
            "seconds": round(elapsed, 2),
            "tokens_per_sec": round(tokens_per_sec, 2),
            "peak_alloc_gb": round(peak_alloc_gb, 3),
            "peak_reserved_gb": round(peak_reserved_gb, 3),
            "total_vram_gb": round(total_gb, 3),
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

        if interrupted:
            return 130

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
