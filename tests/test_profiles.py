"""GPU VRAM 기반 프로파일 선택 및 덮어쓰기 로직 단위 테스트."""

from __future__ import annotations

import pytest

from svg_make.profiles import (
    PROFILES,
    apply_overrides,
    estimate_memory_gb,
    select_profile,
)


@pytest.mark.parametrize(
    ("total_gb", "expected_name"),
    [
        (6.0, "P6"),
        (8.0, "P8"),
        (10.0, "P10"),
        (12.0, "P12"),
        (16.0, "P12"),
    ],
)
def test_select_profile_by_total_vram(total_gb: float, expected_name: str) -> None:
    """총 VRAM 구간별로 기대되는 프로파일이 선택되어야 한다."""
    profile, warnings = select_profile(total_gb=total_gb)
    assert profile.name == expected_name
    assert warnings == []


def test_downgrade_p10_when_free_vram_low() -> None:
    """RTX 3080 10GB에서 여유 VRAM이 8.2GB이면 P8로 하향되고 경고가 발생해야 한다."""
    profile, warnings = select_profile(total_gb=10.0, free_gb=8.2)
    assert profile.name == "P8"
    assert profile.quant == "int8"
    assert len(warnings) >= 1


def test_downgrade_p8_when_free_vram_low() -> None:
    """RTX 3070 8GB에서 여유 VRAM이 6.0GB이면 P6으로 하향되고 경고가 발생해야 한다."""
    profile, warnings = select_profile(total_gb=8.0, free_gb=6.0)
    assert profile.name == "P6"
    assert profile.quant == "nf4"
    assert len(warnings) >= 1


def test_p6_low_free_vram_keeps_p6_with_warning() -> None:
    """P6에서 여유 VRAM이 5.0GB 미만이면 P6을 유지하되 경고를 출력해야 한다."""
    profile, warnings = select_profile(total_gb=6.0, free_gb=4.4)
    assert profile.name == "P6"
    assert len(warnings) == 1


def test_apply_overrides() -> None:
    """--quant 등 CLI 옵션 덮어쓰기가 정상 동작해야 한다."""
    base = PROFILES["P8"]
    overridden = apply_overrides(
        base,
        quant="nf4",
        sam_chunk=1024,
        max_new_tokens=16000,
        offload_vision=False,
    )
    assert overridden.name == "P8"
    assert overridden.quant == "nf4"
    assert overridden.sam_chunk == 1024
    assert overridden.max_new_tokens == 16000
    assert overridden.offload_vision is False
    # 원본 프로파일 불변성 확인
    assert base.quant == "int8"


def test_apply_overrides_invalid_quant() -> None:
    """지원하지 않는 양자화 방식은 ValueError를 발생시켜야 한다."""
    with pytest.raises(ValueError):
        apply_overrides(PROFILES["P6"], quant="fp8")


def test_estimate_memory_ordering() -> None:
    """양자화 정밀도가 높을수록 예상 LM 메모리 사용량이 커야 한다."""
    m6 = estimate_memory_gb(PROFILES["P6"], resolution=2048)
    m8 = estimate_memory_gb(PROFILES["P8"], resolution=2048)
    m10 = estimate_memory_gb(PROFILES["P10"], resolution=2048)
    assert m6["lm_weights_gb"] < m8["lm_weights_gb"] < m10["lm_weights_gb"]
    assert m6["prefill_peak_gb"] < 5.5
    assert m6["decode_peak_gb"] < 5.5
