"""Unlimited-SVG 모델 및 토크나이저 로드 모듈 (NF4 / INT8 / BF16 지원)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

# MoE routed experts(2,112개 Linear)만 양자화하기 위한 제외 목록.
# 주의: "gate"를 넣으면 부분 문자열 매칭으로 expert의 gate_proj까지 제외되므로 넣지 않는다.
# MoEGate는 nn.Linear가 아니므로 원래 양자화 대상이 아니다.
SKIP_EXPERTS_ONLY: list[str] = [
    "sam_model",
    "vision_model",
    "projector",
    "lm_head",
    "self_attn",
    "shared_experts",
    "layers.0.mlp",
]

# 대체 제외 목록: 비전 타워와 lm_head만 제외하고 LM 전체 Linear(2,196개) 양자화
SKIP_ALL_LM: list[str] = [
    "sam_model",
    "vision_model",
    "projector",
    "lm_head",
]


def check_safetensors_metadata(model_dir: str | Path) -> None:
    """단일 safetensors shard의 메타데이터 누락 여부를 사전 검사한다."""
    model_path = Path(model_dir)
    shards = sorted(model_path.glob("model*.safetensors"))
    if len(shards) == 1:
        with safe_open(shards[0], framework="pt", device="cpu") as f:
            meta = f.metadata()
        if meta is None:
            raise RuntimeError(
                f"{shards[0]} 파일에 safetensors 메타데이터가 없습니다.\n"
                "양자화 로드 전에 아래 명령으로 메타데이터를 보정해 주세요:\n"
                "  uv run python scripts/fix_safetensors_metadata.py"
            )


def load_model(
    model_dir: str | Path,
    quant: str,
    *,
    skip_modules: list[str] | None = None,
    device_index: int = 0,
    local_files_only: bool = True,
) -> tuple[Any, Any]:
    """지정된 양자화 모드로 Unlimited-SVG 토크나이저와 모델을 GPU에 로드한다.

    Args:
        model_dir: 로컬 모델 디렉터리 경로.
        quant: "nf4" | "int8" | "bf16".
        skip_modules: 양자화에서 제외할 모듈 이름 패턴 목록. None이면 SKIP_EXPERTS_ONLY 사용.
        device_index: CUDA GPU 인덱스 (기본값: 0).
        local_files_only: 폐쇄망/오프라인 환경에서 Hugging Face Hub 접속 시도를 차단 (기본값: True).

    Returns:
        (tokenizer, model) 튜플.
    """
    model_path_obj = Path(model_dir)
    if not model_path_obj.exists():
        raise FileNotFoundError(
            f"로컬 모델 디렉터리를 찾을 수 없습니다: {model_path_obj}\n"
            "먼저 scripts/download_model.ps1로 모델을 다운로드하거나, "
            "폐쇄망 환경에서는 models/Unlimited-SVG 폴더를 수동 반입해 주세요."
        )
    model_path = str(model_path_obj)
    check_safetensors_metadata(model_path)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )

    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "local_files_only": local_files_only,
        "use_safetensors": True,
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "eager",
        "low_cpu_mem_usage": True,
        "device_map": {"": device_index},
    }

    skip = list(SKIP_EXPERTS_ONLY if skip_modules is None else skip_modules)

    if quant == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=skip,
        )
    elif quant == "int8":
        # BF16 입력이 INT8 expert를 통과할 때마다 매 레이어 수십만 줄 경고가 쏟아져
        # 속도가 급감하는 문제를 막기 위해 해당 모듈 로거의 WARNING 출력을 억제한다.
        logging.getLogger("bitsandbytes.autograd._functions").setLevel(logging.ERROR)
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_skip_modules=skip,
        )
    elif quant == "bf16":
        pass
    else:
        raise ValueError(f"지원하지 않는 양자화 방식입니다: {quant}")

    # 주의: bnb 4bit/8bit 모델은 최상위에서 .cuda() / .to()를 호출하면 오류가 발생한다.
    # device_map={"": device_index}로 이미 GPU에 배치되므로 .eval()만 호출한다.
    model = AutoModel.from_pretrained(model_path, **kwargs).eval()
    return tokenizer, model


def inspect_quantization(model: Any) -> dict[str, Any]:
    """모델 내부의 양자화 레이어 개수와 비전 모듈의 dtype을 점검하여 반환한다."""
    linear_4bit = 0
    linear_8bit = 0
    linear_fp = 0
    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name == "Linear4bit":
            linear_4bit += 1
        elif cls_name == "Linear8bitLt":
            linear_8bit += 1
        elif isinstance(mod, torch.nn.Linear):
            linear_fp += 1

    vision_dtypes: dict[str, set[str]] = {}
    vision_quantized: dict[str, int] = {}
    inner = getattr(model, "model", model)
    for attr in ("sam_model", "vision_model", "projector"):
        sub = getattr(inner, attr, None)
        if sub is None:
            continue
        vision_dtypes[attr] = {str(p.dtype) for p in sub.parameters()}
        vision_quantized[attr] = sum(
            1
            for m in sub.modules()
            if type(m).__name__ in ("Linear4bit", "Linear8bitLt")
        )

    return {
        "linear_4bit_count": linear_4bit,
        "linear_8bit_count": linear_8bit,
        "linear_fp_count": linear_fp,
        "vision_dtypes": {k: sorted(v) for k, v in vision_dtypes.items()},
        "vision_quantized": vision_quantized,
    }
