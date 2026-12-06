"""ChunkedDynamicCache 비트 일치성, wrap_generate 주입, 실효 VRAM 프로파일 선택 테스트."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from transformers.cache_utils import DynamicCache

from svg_make.generation import (
    ChunkedDynamicCache,
    RepetitionLoopStoppingCriteria,
    detect_token_repetition_loop,
    wrap_generate,
)
from svg_make.gui.server import _resolve_profile


def test_chunked_dynamic_cache_matches_dynamic_cache_bit_exact() -> None:
    """ChunkedDynamicCache는 프리필 + 다중 청크 디코딩에서 DynamicCache와 비트 일치해야 한다."""
    torch.manual_seed(42)
    num_layers = 4
    chunk_size = 8
    ref = DynamicCache()
    chunked = ChunkedDynamicCache(chunk_size=chunk_size, num_layers=num_layers)

    # 1) Prefill (6토큰)
    for layer_idx in range(num_layers):
        k = torch.randn(1, 2, 6, 16, dtype=torch.bfloat16)
        v = torch.randn(1, 2, 6, 16, dtype=torch.bfloat16)
        ref_k, ref_v = ref.update(k, v, layer_idx)
        chk_k, chk_v = chunked.update(k, v, layer_idx)
        assert torch.equal(ref_k, chk_k)
        assert torch.equal(ref_v, chk_v)

    assert chunked.get_seq_length() == 6
    assert chunked.seen_tokens == 6
    assert chunked.resize_count == 0

    # 2) Decode 20토큰 (총 26토큰 -> 8 -> 16 -> 24 -> 32로 레이어당 3회씩만 확장)
    for _ in range(20):
        for layer_idx in range(num_layers):
            k = torch.randn(1, 2, 1, 16, dtype=torch.bfloat16)
            v = torch.randn(1, 2, 1, 16, dtype=torch.bfloat16)
            ref_k, ref_v = ref.update(k, v, layer_idx)
            chk_k, chk_v = chunked.update(k, v, layer_idx)
            assert torch.equal(ref_k, chk_k)
            assert torch.equal(ref_v, chk_v)

    assert len(chunked) == num_layers
    assert chunked.get_seq_length() == 26
    assert chunked.seen_tokens == 26
    assert chunked.resize_count == num_layers * 3

    # 3) crop / legacy 변환 정합성 검증
    ref.crop(15)
    chunked.crop(15)
    assert chunked.get_seq_length() == 15
    assert chunked.seen_tokens == 15
    for (rk, rv), (ck, cv) in zip(ref.to_legacy_cache(), chunked.to_legacy_cache()):
        assert torch.equal(rk, ck)
        assert torch.equal(rv, cv)


def test_wrap_generate_injects_fresh_chunked_cache() -> None:
    """wrap_generate는 매 generate 호출마다 새 ChunkedDynamicCache를 주입해야 한다."""
    seen_caches: list[Any] = []

    class DummyModel:
        config = SimpleNamespace(num_hidden_layers=12)

        def generate(self, *args: Any, **kwargs: Any) -> str:
            seen_caches.append(kwargs.get("past_key_values"))
            return "ok"

    model = DummyModel()
    state: dict[str, Any] = {
        "max_new_tokens": 100,
        "temperature": 0.0,
        "top_p": 1.0,
        "streamer": None,
    }
    wrap_generate(model, state)

    assert model.generate(use_cache=True) == "ok"
    assert model.generate(use_cache=True) == "ok"
    assert len(seen_caches) == 2
    assert isinstance(seen_caches[0], ChunkedDynamicCache)
    assert isinstance(seen_caches[1], ChunkedDynamicCache)
    assert seen_caches[0] is not seen_caches[1]
    assert seen_caches[0]._num_layers == 12

    # kv_cache_chunk_size=0이면 주입 비활성화
    state["kv_cache_chunk_size"] = 0
    assert model.generate(use_cache=True) == "ok"
    assert seen_caches[2] is None


def test_resolve_profile_uses_effective_free_vram_when_model_loaded() -> None:
    """모델이 이미 로드되어 free_gb가 줄어든 2회차 실행에서도 P12를 유지해야 한다."""
    gpu_info = {
        "available": True,
        "total_gb": 15.89,
        "free_gb": 8.10,  # 모델 6.5 GiB가 이미 VRAM에 올라가 있는 상태
        "effective_free_gb": 14.60,
        "allocated_gb": 5.58,
        "reserved_gb": 6.50,
    }
    profile, warnings = _resolve_profile(
        profile_name="auto",
        quant=None,
        sam_chunk=None,
        max_new_tokens=None,
        offload_vision=None,
        gpu_info=gpu_info,
    )
    assert profile.name == "P12"
    assert profile.quant == "bf16"
    assert profile.offload_vision is False
    assert warnings == []


def test_load_model_enforces_local_files_only_for_offline(tmp_path) -> None:
    """폐쇄망 보호를 위해 load_model은 기본 local_files_only=True이고 없는 경로에서 즉시 실패해야 한다."""
    import inspect
    import pytest
    from svg_make.loader import load_model

    sig = inspect.signature(load_model)
    assert sig.parameters["local_files_only"].default is True

    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "nonexistent_model", quant="nf4")


def test_gui_static_has_no_external_cdn_links() -> None:
    """폐쇄망 호환성을 위해 GUI 정적 자산(HTML/CSS/JS)에 외부 CDN URL이 없어야 한다."""
    import re
    from pathlib import Path

    static_dir = Path(__file__).resolve().parent.parent / "svg_make" / "gui" / "static"
    url_re = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
    allowed = {"http://www.w3.org/2000/svg", "http://www.w3.org/1999/xlink"}

    found: list[str] = []
    for path in static_dir.iterdir():
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for m in url_re.findall(text):
            if m not in allowed:
                found.append(f"{path.name}: {m}")

    assert found == [], f"외부 URL/CDN 참조가 발견되었습니다: {found}"


def test_repetition_loop_detector_catches_loop_and_allows_valid_svg() -> None:
    """동일 패턴 연속 반복은 즉시 감지하되, 좌표가 변하는 정상 SVG 시퀀스는 오탐하지 않아야 한다."""
    # 정상 시퀀스: 좌표가 계속 바뀌는 300토큰 -> 오탐 없음
    normal = list(range(100, 400))
    hit, period, repeats = detect_token_repetition_loop(normal, min_window=160, max_period=24)
    assert hit is False and period == 0 and repeats == 0

    # 실제 Die_carrier 장애 패턴 모사: 3토큰 주기("1067", " ", "0") 반복
    loop_seq = list(range(50)) + [1067, 220, 15] * 60
    hit, period, repeats = detect_token_repetition_loop(loop_seq, min_window=160, max_period=24)
    assert hit is True
    assert period == 3
    assert repeats >= 50

    # StoppingCriteria가 프롬프트 길이를 제외하고 반복 루프에서 정확히 True를 반환해야 한다.
    criteria = RepetitionLoopStoppingCriteria(min_window=40, max_period=8, check_every=1)
    scores = torch.zeros((1, 10))
    # 프롬프트 30토큰 + 초기 1토큰 (아직 루프 아님)
    ids = torch.tensor([list(range(31))], dtype=torch.long)
    assert criteria(ids, scores) is False
    # 44토큰 반복 추가
    loop_ids = torch.tensor([list(range(30)) + [7, 8, 9] * 16], dtype=torch.long)
    assert criteria(loop_ids, scores) is True
    assert criteria.triggered is True
    assert criteria.period == 3
