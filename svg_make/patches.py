"""Unlimited-SVG 원격 코드를 수정하지 않고 적용하는 런타임 몽키패치 모음."""

from __future__ import annotations

import sys
import types
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.hooks import RemovableHandle


def install_sam_chunked_attention(model: Any, chunk: int) -> int:
    """SAM의 상대위치(rel-pos) global attention을 쿼리 청크 단위로 계산하도록 교체한다.

    원본 deepencoder.py의 Attention.forward는 2048x2048 입력(L=16384)에서
    (B, 12, 16384, 16384) 크기의 bias 텐서(~6.4GB)를 한 번에 생성하여 OOM을 유발한다.
    쿼리를 chunk 행씩 나누어 bias를 부분 생성하고 SDPA를 수행하면 수학적으로 동일한 결과를
    훨씬 적은 VRAM으로 계산할 수 있다.

    Args:
        model: 로드된 UnlimitedSVGForCausalLM 모델.
        chunk: 쿼리 청크 크기 (행 수, 예: 1024 / 2048 / 4096).

    Returns:
        forward를 교체한 Attention 모듈 개수.
    """
    if chunk <= 0:
        raise ValueError(f"chunk는 양수여야 합니다: {chunk}")

    sam = model.model.sam_model
    patched = 0

    for mod in sam.modules():
        if type(mod).__name__ != "Attention" or not getattr(mod, "use_rel_pos", False):
            continue

        # 이미 패치된 경우 중복 래핑 방지 (원본 forward 복구 후 재적용)
        orig_forward = getattr(mod, "_orig_forward_before_chunk_patch", mod.forward)
        mod._orig_forward_before_chunk_patch = orig_forward

        remote_module = sys.modules[type(mod).__module__]
        add_rel = remote_module.add_decomposed_rel_pos

        def chunked_forward(
            self: Any,
            x: torch.Tensor,
            _orig: Any = orig_forward,
            _add_rel: Any = add_rel,
            _chunk: int = chunk,
        ) -> torch.Tensor:
            bsz, height, width, _ = x.shape
            seq_len = height * width
            # window attention(14x14=196) 등 청크보다 작은 시퀀스는 원본 경로 사용
            if seq_len <= _chunk:
                return _orig(x)

            num_heads = self.num_heads
            qkv = (
                self.qkv(x)
                .reshape(bsz, seq_len, 3, num_heads, -1)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv.reshape(3, bsz * num_heads, seq_len, -1).unbind(0)

            rel_h, rel_w = _add_rel(
                q, self.rel_pos_h, self.rel_pos_w, (height, width), (height, width)
            )
            q = q.view(bsz, num_heads, seq_len, -1)
            k = k.view(bsz, num_heads, seq_len, -1)
            v = v.view(bsz, num_heads, seq_len, -1)

            rel_h = rel_h.view(bsz, num_heads, seq_len, height, 1)
            rel_w = rel_w.view(bsz, num_heads, seq_len, 1, width)

            out = torch.empty_like(q)
            for start in range(0, seq_len, _chunk):
                end = min(start + _chunk, seq_len)
                bias = (rel_h[:, :, start:end] + rel_w[:, :, start:end]).reshape(
                    bsz, num_heads, end - start, seq_len
                )
                if bias.dtype != q.dtype:
                    bias = bias.to(q.dtype)
                out[:, :, start:end] = F.scaled_dot_product_attention(
                    q[:, :, start:end], k, v, attn_mask=bias
                )
                del bias

            del rel_h, rel_w, q, k, v, qkv
            x_out = (
                out.view(bsz, num_heads, height, width, -1)
                .permute(0, 2, 3, 1, 4)
                .reshape(bsz, height, width, -1)
            )
            return self.proj(x_out)

        mod.forward = types.MethodType(chunked_forward, mod)
        patched += 1

    return patched


def install_vision_offload(model: Any) -> RemovableHandle:
    """projector 순전파 직후 SAM/CLIP 비전 타워를 CPU로 오프로드하는 훅을 등록한다.

    crop_mode=False(단일 전역 뷰)에서는 prefill 시 projector가 1회만 호출되며,
    이후 긴 SVG 디코딩 단계에서는 비전 모듈이 전혀 사용되지 않는다.
    """
    inner = model.model

    def _offload_hook(module: Any, args: Any, output: Any) -> None:
        inner.sam_model.to("cpu")
        inner.vision_model.to("cpu")
        torch.cuda.empty_cache()

    return inner.projector.register_forward_hook(_offload_hook)


def ensure_vision_on_gpu(model: Any, device: str | torch.device = "cuda") -> None:
    """다음 이미지 추론을 시작하기 전에 비전 타워를 다시 GPU로 올린다."""
    inner = model.model
    inner.sam_model.to(device)
    inner.vision_model.to(device)
