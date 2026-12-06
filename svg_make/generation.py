"""스트리밍 UTF-8 파일 기록 및 model.generate 인자 래핑 모듈."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from transformers import StoppingCriteria, TextStreamer
from transformers.cache_utils import DynamicCache

# 기본 KV 캐시 청크 확장 단위 (토큰 수).
# 매 토큰 torch.cat 재할당 대신 2048토큰 단위로 버퍼를 확장해 Windows CUDA 단편화를 방지한다.
DEFAULT_KV_CACHE_CHUNK_SIZE = 2048

# 이미지 유형별 권장 temperature 프리셋 (원본 README 권장값 기반)
TEMPERATURE_PRESETS: dict[str, float] = {
    "cad": 0.0,
    "chart": 0.0,
    "diagram": 0.0,
    "photo": 0.6,
}


class ChunkedDynamicCache(DynamicCache):
    """청크 단위로 버퍼를 확장하는 KV 캐시 (Windows CUDA 메모리 단편화 방지).

    기본 DynamicCache는 매 생성 토큰마다 모든 레이어의 K/V 텐서를 torch.cat으로
    조금씩 키워 재할당하므로, Windows PyTorch(expandable_segments 미지원)에서
    10K+ 장문 생성 시 reserved VRAM이 물리 VRAM을 넘어 Sysmem Fallback을 유발한다.

    시퀀스 축(dim=-2)을 chunk_size 단위로 미리 확보해 in-place 슬라이스 기록을 수행하고,
    확장 직후 empty_cache()로 이전 버퍼 세그먼트를 즉시 반환하여 reserved VRAM을 안정화한다.
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_KV_CACHE_CHUNK_SIZE,
        num_layers: int | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size는 양수여야 합니다: {chunk_size}")
        super().__init__()
        self.chunk_size = int(chunk_size)
        self._num_layers = num_layers
        self._key_buffers: list[torch.Tensor | None] = []
        self._value_buffers: list[torch.Tensor | None] = []
        self._seq_lengths: list[int] = []
        self._grown_this_step = False
        self.resize_count = 0

    def _next_capacity(self, required: int) -> int:
        return ((required + self.chunk_size - 1) // self.chunk_size) * self.chunk_size

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx == 0:
            if self._grown_this_step:
                if key_states.is_cuda:
                    torch.cuda.empty_cache()
                self._grown_this_step = False
            self._seen_tokens += int(key_states.shape[-2])

        while len(self.key_cache) <= layer_idx:
            self.key_cache.append([])
            self.value_cache.append([])
            self._key_buffers.append(None)
            self._value_buffers.append(None)
            self._seq_lengths.append(0)

        add_len = int(key_states.shape[-2])
        cur_len = self._seq_lengths[layer_idx]
        new_len = cur_len + add_len
        k_buf = self._key_buffers[layer_idx]
        v_buf = self._value_buffers[layer_idx]

        if k_buf is None or v_buf is None:
            cap = self._next_capacity(new_len)
            k_buf = torch.empty(
                (*key_states.shape[:-2], cap, key_states.shape[-1]),
                dtype=key_states.dtype,
                device=key_states.device,
            )
            v_buf = torch.empty(
                (*value_states.shape[:-2], cap, value_states.shape[-1]),
                dtype=value_states.dtype,
                device=value_states.device,
            )
            k_buf[..., :new_len, :] = key_states
            v_buf[..., :new_len, :] = value_states
            self._key_buffers[layer_idx] = k_buf
            self._value_buffers[layer_idx] = v_buf
        elif new_len > int(k_buf.shape[-2]):
            cap = self._next_capacity(new_len)
            new_k = torch.empty(
                (*k_buf.shape[:-2], cap, k_buf.shape[-1]),
                dtype=k_buf.dtype,
                device=k_buf.device,
            )
            new_v = torch.empty(
                (*v_buf.shape[:-2], cap, v_buf.shape[-1]),
                dtype=v_buf.dtype,
                device=v_buf.device,
            )
            new_k[..., :cur_len, :] = k_buf[..., :cur_len, :]
            new_v[..., :cur_len, :] = v_buf[..., :cur_len, :]
            new_k[..., cur_len:new_len, :] = key_states
            new_v[..., cur_len:new_len, :] = value_states
            # 이전 버퍼 참조를 즉시 해제하고 CUDA 캐시를 비워 6GB GPU에서도
            # 12개 레이어 동시 확장으로 인한 순간 reserved 피크를 최소화한다.
            self.key_cache[layer_idx] = new_k[..., :new_len, :]
            self.value_cache[layer_idx] = new_v[..., :new_len, :]
            self._key_buffers[layer_idx] = new_k
            self._value_buffers[layer_idx] = new_v
            del k_buf, v_buf
            k_buf, v_buf = new_k, new_v
            self._grown_this_step = True
            self.resize_count += 1
            if key_states.is_cuda:
                torch.cuda.empty_cache()
        else:
            k_buf[..., cur_len:new_len, :] = key_states
            v_buf[..., cur_len:new_len, :] = value_states

        self._seq_lengths[layer_idx] = new_len
        self.key_cache[layer_idx] = k_buf[..., :new_len, :]
        self.value_cache[layer_idx] = v_buf[..., :new_len, :]

        if (
            self._grown_this_step
            and self._num_layers is not None
            and layer_idx == self._num_layers - 1
        ):
            if key_states.is_cuda:
                torch.cuda.empty_cache()
            self._grown_this_step = False

        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = self.get_seq_length() - abs(max_length)
        if self.get_seq_length() <= max_length:
            return
        self._seen_tokens = max_length
        for idx in range(len(self.key_cache)):
            k_buf = self._key_buffers[idx]
            v_buf = self._value_buffers[idx]
            if k_buf is not None and v_buf is not None:
                self._seq_lengths[idx] = max_length
                self.key_cache[idx] = k_buf[..., :max_length, :]
                self.value_cache[idx] = v_buf[..., :max_length, :]

    def batch_repeat_interleave(self, repeats: int) -> None:
        for idx in range(len(self.key_cache)):
            k_buf = self._key_buffers[idx]
            v_buf = self._value_buffers[idx]
            if k_buf is not None and v_buf is not None:
                cur_len = self._seq_lengths[idx]
                self._key_buffers[idx] = k_buf.repeat_interleave(repeats, dim=0)
                self._value_buffers[idx] = v_buf.repeat_interleave(repeats, dim=0)
                self.key_cache[idx] = self._key_buffers[idx][..., :cur_len, :]
                self.value_cache[idx] = self._value_buffers[idx][..., :cur_len, :]

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        for idx in range(len(self.key_cache)):
            k_buf = self._key_buffers[idx]
            v_buf = self._value_buffers[idx]
            if k_buf is not None and v_buf is not None:
                cur_len = self._seq_lengths[idx]
                self._key_buffers[idx] = k_buf[indices, ...]
                self._value_buffers[idx] = v_buf[indices, ...]
                self.key_cache[idx] = self._key_buffers[idx][..., :cur_len, :]
                self.value_cache[idx] = self._value_buffers[idx][..., :cur_len, :]


class Utf8FileStreamer(TextStreamer):
    """생성 중인 토큰을 UTF-8 파일에 실시간 기록하고 생성 속도를 집계한다.

    OOM이나 사용자 중단(Ctrl+C)이 발생해도 중단 직전까지의 생성 텍스트가 파일에 보존된다.
    """

    def __init__(
        self,
        tokenizer: Any,
        output_path: str | Path,
        *,
        log_every: int = 500,
    ) -> None:
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=False)
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.output_path.open("w", encoding="utf-8")
        self.log_every = log_every
        self.generated_tokens = 0
        self.start_time = time.perf_counter()
        self.first_token_time: float | None = None
        self._last_logged = 0

    def put(self, value: Any) -> None:
        if not self.next_tokens_are_prompt:
            now = time.perf_counter()
            if self.first_token_time is None:
                self.first_token_time = now
            self.generated_tokens += int(value.numel())
            if (
                self.log_every > 0
                and self.generated_tokens - self._last_logged >= self.log_every
            ):
                self._last_logged = self.generated_tokens
                decode_elapsed = max(now - self.first_token_time, 1e-6)
                tps = self.generated_tokens / decode_elapsed
                total_elapsed = now - self.start_time
                print(
                    f"  [생성 진행] {self.generated_tokens:,} 토큰 "
                    f"({tps:.1f} tok/s, 누적 {total_elapsed:.1f}초)",
                    flush=True,
                )
        super().put(value)

    def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
        if not self._file.closed:
            self._file.write(text)
            self._file.flush()
        if stream_end:
            self.close()

    def close(self) -> None:
        """열려 있는 출력 파일을 안전하게 닫는다."""
        if not self._file.closed:
            self._file.flush()
            self._file.close()


def detect_token_repetition_loop(
    token_ids: Sequence[int],
    *,
    min_window: int = 160,
    max_period: int = 24,
) -> tuple[bool, int, int]:
    """생성 토큰 꼬리에서 동일 패턴의 무한 반복 루프를 감지한다.

    Args:
        token_ids: 지금까지 생성된 토큰 ID 시퀀스(또는 마지막 min_window 이상 조각).
        min_window: 반복 판정에 필요한 최소 연속 반복 토큰 수 (기본 160토큰).
        max_period: 검사할 최대 주기 토큰 길이 (기본 1~24토큰).

    Returns:
        `(감지 여부, 주기 토큰 수, 반복 횟수)` 튜플.
    """
    n = len(token_ids)
    if n < min_window:
        return False, 0, 0

    tail = list(token_ids[-min_window:])
    upper = min(max_period, min_window // 4)
    for period in range(1, upper + 1):
        if tail[period:] == tail[:-period]:
            return True, period, min_window // period
    return False, 0, 0


class RepetitionLoopStoppingCriteria(StoppingCriteria):
    """AI SVG 디코딩 중 동일 토큰 반복 루프 폭주를 실시간 감지해 조기 중단한다."""

    def __init__(
        self,
        *,
        min_window: int = 160,
        max_period: int = 24,
        check_every: int = 8,
        on_detected: Callable[[int, int], None] | None = None,
    ) -> None:
        self.min_window = int(min_window)
        self.max_period = int(max_period)
        self.check_every = max(1, int(check_every))
        self.on_detected = on_detected
        self.triggered = False
        self.period = 0
        self.repeats = 0
        self._prompt_len: int | None = None
        self._steps = 0

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any
    ) -> bool:
        if self.triggered:
            return True
        seq_len = int(input_ids.shape[-1])
        if self._prompt_len is None:
            self._prompt_len = max(0, seq_len - 1)
        gen_len = seq_len - self._prompt_len
        self._steps += 1
        if gen_len < self.min_window or (self._steps % self.check_every) != 0:
            return False

        tail = input_ids[0, -self.min_window :].tolist()
        hit, period, repeats = detect_token_repetition_loop(
            tail,
            min_window=self.min_window,
            max_period=self.max_period,
        )
        if hit:
            self.triggered = True
            self.period = period
            self.repeats = repeats
            if self.on_detected is not None:
                self.on_detected(period, repeats)
            return True
        return False


def wrap_generate(model: Any, state: dict[str, Any]) -> None:
    """model.infer() 내부에서 호출되는 model.generate의 생성 파라미터를 제어하도록 래핑한다.

    Args:
        model: 로드된 UnlimitedSVGForCausalLM 모델.
        state: 실행 시마다 갱신되는 딕셔너리.
            필수 키: max_new_tokens, temperature, top_p, streamer
    """
    original = getattr(model, "_orig_generate_before_wrap", model.generate)
    model._orig_generate_before_wrap = original

    def wrapped_generate(*args: Any, **kwargs: Any) -> Any:
        # 원본 infer()가 넘기는 temperature=0.0, no_repeat_ngram_size=35 등을 덮어쓴다.
        kwargs.pop("temperature", None)
        kwargs.pop("top_p", None)
        kwargs.update(
            max_new_tokens=state["max_new_tokens"],
            no_repeat_ngram_size=0,
            repetition_penalty=1.0,
            streamer=state["streamer"],
        )
        criteria = state.get("stopping_criteria")
        if criteria is not None:
            kwargs["stopping_criteria"] = criteria
        temperature = float(state.get("temperature", 0.0))
        if temperature > 0.0:
            kwargs.update(
                do_sample=True,
                temperature=temperature,
                top_p=float(state.get("top_p", 1.0)),
            )
        else:
            kwargs.update(do_sample=False)

        # 매 생성 호출마다 청크 사전할당 KV 캐시를 주입해 Windows CUDA 단편화를 방지한다.
        injected_cache = False
        if kwargs.get("use_cache", True) and kwargs.get("past_key_values") is None:
            chunk_size = int(
                state.get("kv_cache_chunk_size", DEFAULT_KV_CACHE_CHUNK_SIZE)
            )
            if chunk_size > 0:
                num_layers = getattr(
                    getattr(model, "config", None), "num_hidden_layers", None
                )
                kwargs["past_key_values"] = ChunkedDynamicCache(
                    chunk_size=chunk_size,
                    num_layers=num_layers,
                )
                injected_cache = True

        try:
            return original(*args, **kwargs)
        finally:
            if injected_cache:
                kwargs.pop("past_key_values", None)

    model.generate = wrapped_generate
