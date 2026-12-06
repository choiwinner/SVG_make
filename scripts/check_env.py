"""Windows + CUDA + bitsandbytes + VTracer + 오프라인 모델 환경 진단 스크립트."""

from __future__ import annotations

import io
import os
import platform
import sys
from pathlib import Path

# 한국어 Windows 콘솔(cp949) 인코딩 오류 방지
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _check_vtracer() -> bool:
    """VTracer 정밀 트레이싱 엔진(CPU)의 설치 및 동작을 확인한다."""
    try:
        import vtracer
        from PIL import Image, ImageDraw

        ver = getattr(vtracer, "__version__", "unknown")
        im = Image.new("RGB", (32, 32), (255, 255, 255))
        ImageDraw.Draw(im).rectangle([6, 6, 25, 25], outline=(0, 0, 0), width=2)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        svg = vtracer.Config(clustering="bw", mode="polygon").convert_bytes(
            buf.getvalue(), format="png"
        )
        ok = "<svg" in svg and "</svg>" in svg
        print(f"VTracer      : {ver} (트레이싱 테스트: {'성공' if ok else '실패'})")
        return ok
    except Exception as exc:
        print(f"[실패] VTracer 확인 오류: {exc}")
        return False


def _check_opencv() -> bool:
    """OpenCV(opencv-python-headless) 실사 전처리(양방향 필터·기술 도식 선화) 동작을 확인한다."""
    try:
        import cv2
        import numpy as np

        img = np.full((32, 32, 3), 240, dtype=np.uint8)
        img[8:24, 8:24] = 40
        sm = cv2.bilateralFilter(img, d=5, sigmaColor=40, sigmaSpace=40)
        edges = cv2.Canny(cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY), 50, 150)
        ok = sm.shape == img.shape and int(edges.max()) > 0
        print(f"OpenCV       : {cv2.__version__} (실사 전처리 테스트: {'성공' if ok else '실패'})")
        return ok
    except Exception as exc:
        print(f"[실패] OpenCV 확인 오류: {exc}")
        return False


def _check_local_model(model_dir: Path) -> None:
    """로컬 모델 폴더와 safetensors 메타데이터 상태를 점검한다."""
    print("\n=== 로컬 모델 및 폐쇄망 준비 상태 ===")
    print(
        f"오프라인 환경: HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE', '(기본 1 적용)')}, "
        "외부 CDN 의존성=없음"
    )
    if not model_dir.exists():
        print(f"[안내] 모델 폴더 없음: {model_dir}")
        print("  - VTracer 정밀 트레이싱 모드는 모델 없이 바로 사용 가능합니다.")
        print(
            "  - AI 시맨틱 모드를 쓰려면 scripts\\download_model.ps1 실행 "
            "또는 폐쇄망에서 models\\Unlimited-SVG 폴더를 별도 반입해 주세요."
        )
        return

    shards = sorted(model_dir.glob("model*.safetensors"))
    if not shards:
        print(f"[경고] {model_dir} 폴더는 있으나 model*.safetensors 가중치 파일이 없습니다.")
        return

    try:
        from safetensors import safe_open

        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as f:
                meta = f.metadata()
            status = "정상" if (meta and meta.get("format") == "pt") else "보정 필요"
            print(f"모델 가중치  : {shard.name} | 메타데이터={meta} ({status})")
            if status != "정상":
                print(
                    "  -> .venv\\Scripts\\python.exe scripts\\fix_safetensors_metadata.py 를 실행하세요."
                )
    except Exception as exc:
        print(f"[경고] safetensors 메타데이터 점검 실패: {exc}")


def main() -> int:
    print("=== Unlimited-SVG Windows 환경 진단 ===")
    print(f"OS           : {platform.platform()}")
    print(f"Python       : {sys.version.split()[0]} ({sys.executable})")

    vtracer_ok = _check_vtracer()
    opencv_ok = _check_opencv()

    try:
        import torch
    except Exception as exc:
        print(f"[실패] torch 불러오기 오류: {exc}")
        return 1

    print(f"PyTorch      : {torch.__version__} (CUDA 빌드: {torch.version.cuda})")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA 사용가능: {cuda_ok}")
    if not cuda_ok:
        print("[실패] CUDA를 사용할 수 없습니다. CPU 전용 PyTorch가 설치되었는지 확인하세요.")
        _check_local_model(Path("models/Unlimited-SVG"))
        return 1

    props = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    bf16_ok = torch.cuda.is_bf16_supported()
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    total_gb = total_bytes / (1024**3)
    free_gb = free_bytes / (1024**3)

    print(f"GPU 이름     : {props.name}")
    print(f"Compute Cap  : {cap}")
    print(f"BF16 지원    : {bf16_ok}")
    print(f"VRAM (전체)  : {total_gb:.2f} GiB ({total_bytes / 1e9:.2f} GB)")
    print(f"VRAM (여유)  : {free_gb:.2f} GiB ({free_bytes / 1e9:.2f} GB)")

    try:
        import transformers

        print(f"Transformers : {transformers.__version__} ({transformers.__file__})")
    except Exception as exc:
        print(f"[실패] transformers 불러오기 오류: {exc}")
        return 1

    # bitsandbytes 4bit 순전파 테스트
    bnb_ok = False
    try:
        import bitsandbytes as bnb

        print(f"bitsandbytes : {bnb.__version__}")
        linear_4bit = bnb.nn.Linear4bit(
            1280,
            896,
            bias=False,
            compute_dtype=torch.bfloat16,
            quant_type="nf4",
            compress_statistics=True,
        ).to("cuda")
        x = torch.randn(1, 1280, dtype=torch.bfloat16, device="cuda")
        with torch.inference_mode():
            y = linear_4bit(x)
        print(f"bnb 4bit 테스트: 성공 (출력 shape={tuple(y.shape)}, dtype={y.dtype})")
        bnb_ok = True
        del linear_4bit, x, y
        torch.cuda.empty_cache()
    except Exception as exc:
        print(f"[실패] bitsandbytes 4bit 순전파 오류: {exc}")

    # 프로파일 선택 및 메모리 예측
    from svg_make.profiles import estimate_memory_gb, select_profile

    profile, warnings = select_profile(total_gb=total_gb, free_gb=free_gb)
    mem = estimate_memory_gb(profile, resolution=2048)
    kv_chunk = 1024 if profile.name == "P6" else 2048

    print("\n=== 추천 AI 프로파일 ===")
    print(
        f"프로파일     : {profile.name} "
        f"(quant={profile.quant}, offload_vision={profile.offload_vision}, "
        f"sam_chunk={profile.sam_chunk}, kv_cache_chunk={kv_chunk}, "
        f"max_new_tokens={profile.max_new_tokens})"
    )
    print(
        f"예상 VRAM    : Prefill ~{mem['prefill_peak_gb']:.2f} GB / "
        f"Decode(30K) ~{mem['decode_peak_gb']:.2f} GB"
    )
    if profile.name == "P8":
        print(
            "[팁] 8GB GPU(RTX 3070 등)에서 속도(2~3배 향상)와 메모리 여유를 최우선으로 하려면 "
            "GUI 양자화 방식에서 'NF4'(--quant nf4) 선택을 권장합니다."
        )
    for w in warnings:
        print(f"[경고] {w}")

    _check_local_model(Path("models/Unlimited-SVG"))

    print("\n=== Windows NVIDIA 드라이버 권장 설정 ===")
    print(
        "VRAM 부족 시 OOM 대신 시스템 RAM으로 넘쳐 극단적으로 느려지는 현상(Sysmem Fallback)을 "
        "방지하려면 아래 설정을 권장합니다:"
    )
    print("  NVIDIA 제어판 → 3D 설정 관리 → 프로그램 설정 → .venv\\Scripts\\python.exe 추가")
    print("  → 'CUDA - 시스템 메모리 대체 정책'을 '시스템 메모리 대체 사용 안 함'으로 변경")

    return 0 if (vtracer_ok and opencv_ok and cuda_ok and bf16_ok and bnb_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
