"""Windows + CUDA + bitsandbytes 환경 진단 및 추천 프로파일 확인 스크립트."""

from __future__ import annotations

import platform
import sys

# 한국어 Windows 콘솔(cp949) 인코딩 오류 방지
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> int:
    print("=== Unlimited-SVG Windows 환경 진단 ===")
    print(f"OS           : {platform.platform()}")
    print(f"Python       : {sys.version.split()[0]} ({sys.executable})")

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

    print("\n=== 추천 프로파일 ===")
    print(
        f"프로파일     : {profile.name} "
        f"(quant={profile.quant}, offload_vision={profile.offload_vision}, "
        f"sam_chunk={profile.sam_chunk}, max_new_tokens={profile.max_new_tokens})"
    )
    print(
        f"예상 VRAM    : Prefill ~{mem['prefill_peak_gb']:.2f} GB / "
        f"Decode(30K) ~{mem['decode_peak_gb']:.2f} GB"
    )
    for w in warnings:
        print(f"[경고] {w}")

    print("\n=== Windows NVIDIA 드라이버 권장 설정 ===")
    print(
        "VRAM 부족 시 OOM 대신 시스템 RAM으로 넘쳐 극단적으로 느려지는 현상(Sysmem Fallback)을 "
        "방지하려면 아래 설정을 권장합니다:"
    )
    print("  NVIDIA 제어판 → 3D 설정 관리 → 프로그램 설정 → .venv\\Scripts\\python.exe 추가")
    print("  → 'CUDA - 시스템 메모리 대체 정책'을 '시스템 메모리 대체 사용 안 함'으로 변경")

    return 0 if (cuda_ok and bf16_ok and bnb_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
