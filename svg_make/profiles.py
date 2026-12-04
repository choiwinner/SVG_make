"""GPU VRAM 용량에 따른 메모리 프로파일 선택 및 VRAM 사용량 추정 모듈."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Profile:
    """GPU VRAM 등급별 실행 프로파일."""

    name: str  # "P6" | "P8" | "P10" | "P12"
    quant: str  # "nf4" | "int8" | "bf16"
    offload_vision: bool
    sam_chunk: int
    max_new_tokens: int = 30000


# VRAM 등급별 기본 프로파일 정의
PROFILES: dict[str, Profile] = {
    "P6": Profile("P6", "nf4", True, 1024, 30000),
    "P8": Profile("P8", "int8", True, 2048, 30000),
    "P10": Profile("P10", "bf16", True, 2048, 30000),
    "P12": Profile("P12", "bf16", False, 4096, 30000),
}

# 프로파일 하향(다운그레이드) 순서 및 여유 VRAM 하한(GB)
_PROFILE_ORDER: tuple[str, ...] = ("P6", "P8", "P10", "P12")
_FREE_VRAM_MIN_GB: dict[str, float] = {
    "P12": 10.5,
    "P10": 8.8,
    "P8": 6.6,
    "P6": 5.0,
}

# 메모리 추정 상수 (GiB 단위, RTX 4050 실측값으로 보정됨)
# 실측 기준: NF4 로드 2.89 GiB, INT8 로드 4.02 GiB, 2048 SAM(chunk=1024) reserved 피크 4.33 GiB
MEMORY_CONSTANTS: dict[str, float] = {
    "cuda_context_gb": 0.70,  # CUDA 컨텍스트 + 메모리 할당기 예약 오버헤드 포함
    "vision_gb": 0.75,
    "base_lm_gb": 0.95,  # 임베딩 + lm_head + attention/dense/shared (BF16)
    "experts_nf4_gb": 1.19,  # 2,112개 NF4 routed experts
    "experts_int8_gb": 2.32,  # 2,112개 INT8 routed experts
    "experts_bf16_gb": 4.51,  # 2,112개 BF16 routed experts
    "kv_gb_per_1k_tokens": 0.0572,  # 2 * 12층 * 1280 * 2바이트 * 1000 / 1024^3
    "decode_work_gb": 0.30,
    "sam_base_activation_gb": 0.34,
}


def select_profile(
    total_gb: float,
    free_gb: float | None = None,
) -> tuple[Profile, list[str]]:
    """총 VRAM으로 기본 프로파일을 고르고, 여유 VRAM이 부족하면 한 단계씩 낮춘다.

    Args:
        total_gb: GPU 총 VRAM (GB).
        free_gb: 현재 사용 가능한 여유 VRAM (GB). None이면 총 VRAM만 사용한다.

    Returns:
        (선택된 Profile, 경고 메시지 목록) 튜플.
    """
    warnings: list[str] = []

    if total_gb < 7.0:
        idx = 0  # P6
    elif total_gb < 9.5:
        idx = 1  # P8
    elif total_gb < 11.5:
        idx = 2  # P10
    else:
        idx = 3  # P12

    if free_gb is not None:
        initial_name = _PROFILE_ORDER[idx]
        while idx > 0 and free_gb < _FREE_VRAM_MIN_GB[_PROFILE_ORDER[idx]]:
            current_name = _PROFILE_ORDER[idx]
            lower_name = _PROFILE_ORDER[idx - 1]
            warnings.append(
                f"여유 VRAM({free_gb:.2f}GB)이 {current_name} 권장 하한"
                f"({_FREE_VRAM_MIN_GB[current_name]:.1f}GB)보다 부족하여 "
                f"{lower_name} 프로파일로 하향 조정합니다."
            )
            idx -= 1

        final_name = _PROFILE_ORDER[idx]
        if final_name == "P6" and free_gb < _FREE_VRAM_MIN_GB["P6"]:
            warnings.append(
                f"여유 VRAM({free_gb:.2f}GB)이 P6 권장 하한"
                f"({_FREE_VRAM_MIN_GB['P6']:.1f}GB)보다 부족합니다. "
                "다른 그래픽 앱/브라우저를 종료하거나 --max-new-tokens를 줄이는 것을 권장합니다."
            )
        elif final_name != initial_name:
            # 이미 하향 경고에 사유가 포함됨
            pass

    return PROFILES[_PROFILE_ORDER[idx]], warnings


def apply_overrides(
    profile: Profile,
    *,
    quant: str | None = None,
    sam_chunk: int | None = None,
    max_new_tokens: int | None = None,
    offload_vision: bool | None = None,
) -> Profile:
    """CLI 옵션으로 프로파일 속성을 덮어쓴 새 Profile을 반환한다."""
    updates: dict[str, object] = {}
    if quant is not None:
        if quant not in ("nf4", "int8", "bf16"):
            raise ValueError(f"지원하지 않는 양자화 방식입니다: {quant}")
        updates["quant"] = quant
    if sam_chunk is not None:
        if sam_chunk <= 0:
            raise ValueError(f"sam_chunk는 양수여야 합니다: {sam_chunk}")
        updates["sam_chunk"] = sam_chunk
    if max_new_tokens is not None:
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens는 양수여야 합니다: {max_new_tokens}")
        updates["max_new_tokens"] = max_new_tokens
    if offload_vision is not None:
        updates["offload_vision"] = offload_vision
    return replace(profile, **updates) if updates else profile


def estimate_memory_gb(
    profile: Profile,
    resolution: int = 2048,
) -> dict[str, float]:
    """프로파일과 해상도를 기준으로 Prefill/Decode 예상 피크 VRAM(GB)을 계산한다."""
    c = MEMORY_CONSTANTS
    experts_key = f"experts_{profile.quant}_gb"
    if experts_key not in c:
        raise ValueError(f"알 수 없는 양자화 방식입니다: {profile.quant}")

    lm_weights_gb = c["base_lm_gb"] + c[experts_key]
    vision_gb = c["vision_gb"]

    # SAM global attention 시퀀스 길이: (resolution / 16)^2
    seq_len = (resolution // 16) ** 2
    eff_chunk = min(profile.sam_chunk, seq_len)
    # 12헤드 * 청크 행 * 전체 키 길이 * BF16(2바이트) (GiB 환산)
    sam_bias_gb = (12 * eff_chunk * seq_len * 2) / (1024**3)
    sam_peak_gb = sam_bias_gb + c["sam_base_activation_gb"]

    kv_gb = (profile.max_new_tokens / 1000.0) * c["kv_gb_per_1k_tokens"]

    prefill_peak_gb = c["cuda_context_gb"] + lm_weights_gb + vision_gb + sam_peak_gb
    decode_vision_gb = 0.0 if profile.offload_vision else vision_gb
    decode_peak_gb = (
        c["cuda_context_gb"]
        + lm_weights_gb
        + decode_vision_gb
        + kv_gb
        + c["decode_work_gb"]
    )

    return {
        "cuda_context_gb": round(c["cuda_context_gb"], 2),
        "lm_weights_gb": round(lm_weights_gb, 2),
        "vision_gb": round(vision_gb, 2),
        "sam_peak_gb": round(sam_peak_gb, 2),
        "kv_gb": round(kv_gb, 2),
        "prefill_peak_gb": round(prefill_peak_gb, 2),
        "decode_peak_gb": round(decode_peak_gb, 2),
        "overall_peak_gb": round(max(prefill_peak_gb, decode_peak_gb), 2),
    }
