"""스트리밍 UTF-8 파일 기록 및 model.generate 인자 래핑 모듈."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from transformers import TextStreamer

# 이미지 유형별 권장 temperature 프리셋 (원본 README 권장값 기반)
TEMPERATURE_PRESETS: dict[str, float] = {
    "cad": 0.0,
    "chart": 0.0,
    "diagram": 0.0,
    "photo": 0.6,
}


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
        temperature = float(state.get("temperature", 0.0))
        if temperature > 0.0:
            kwargs.update(
                do_sample=True,
                temperature=temperature,
                top_p=float(state.get("top_p", 1.0)),
            )
        else:
            kwargs.update(do_sample=False)
        return original(*args, **kwargs)

    model.generate = wrapped_generate
