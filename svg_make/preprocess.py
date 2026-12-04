"""이미지 전처리 모듈 (EXIF 보정, 알파 채널 흰색 합성, 정사각 패딩)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps


def flatten_alpha(image: Image.Image) -> Image.Image:
    """투명 픽셀이 검게 변하지 않도록 흰색 배경 위에 합성하여 RGB로 변환한다."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare_image(
    image_path: str | Path,
    output_path: str | Path,
    resolution: int = 2048,
) -> Path:
    """원본 infer_hf.py와 동일하게 이미지를 전처리하여 PNG 파일로 저장한다.

    1. EXIF 방향 메타데이터에 따라 회전 보정
    2. 투명(알파) 픽셀을 흰색으로 합성
    3. 가로세로 비율을 유지하면서 긴 변을 resolution으로 리사이즈 후
       회색 (127, 127, 127) 정사각형 캔버스 중앙에 패딩
    """
    src = Path(image_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(src) as img:
        transposed = ImageOps.exif_transpose(img)
        flattened = flatten_alpha(transposed)
        padded = ImageOps.pad(
            flattened,
            (resolution, resolution),
            method=Image.Resampling.BICUBIC,
            color=(127, 127, 127),
        )
        padded.save(dst, format="PNG")

    return dst
