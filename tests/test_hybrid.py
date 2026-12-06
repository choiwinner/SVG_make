"""하이브리드 AI 합성 모듈(svg_make/hybrid.py) 단위 테스트."""

from __future__ import annotations

from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw

from svg_make.hybrid import (
    compose_hybrid_svg,
    compute_pad_layout,
    pad_image_exact,
    prepare_hybrid_ai_conditioning_image,
)
from svg_make.layers import parse_svg_layers

SAMPLE_AI_WITH_TYPOS = """<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
  <defs>
    <linearGradient id="metal" x1="0" y1="0" x2="1" y2="1">
      <stop stop-color="#a0a0a0"/>
      <stop offset="1" stop-color="#606060"/>
    </linearGradient>
  </defs>
  <g id="background">
    <path fill="#fff" d="M0 0H1024V1024H0Z"/>
  </g>
  <g id="upper-cover">
    <rect x="260" y="180" width="500" height="240" fill="#181a18"/>
    <text x="450" y="300" fill="#fff">VE LRET</text>
  </g>
  <g id="lower-metal">
    <rect x="260" y="460" width="500" height="360" fill="url(#metal)"/>
    <circle cx="80" cy="800" r="30" fill="#eab308"/>
    <text x="450" y="640" fill="#333">TEB PIE</text>
  </g>
</svg>"""


def _make_dark_lid_and_metal_photo() -> Image.Image:
    """흰 배경 위에 어두운 커버(흰 각인 포함)와 회색 금속 본체가 있는 합성 제품 사진을 만든다."""
    img = Image.new("RGB", (400, 480), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # 상단 흑색 커버 + 밝은 흰색 각인 블록
    draw.rectangle([70, 50, 330, 210], fill=(22, 24, 22))
    draw.rectangle([155, 110, 245, 130], fill=(235, 235, 235))
    draw.rectangle([170, 145, 230, 162], fill=(235, 235, 235))
    # 하단 금속 본체 + 골드 칩
    draw.rectangle([70, 240, 330, 430], fill=(150, 155, 160), outline=(45, 48, 52), width=4)
    draw.rectangle([140, 290, 260, 380], fill=(225, 190, 55), outline=(95, 78, 20), width=3)
    return img


def test_pad_layout_and_conditioning_image() -> None:
    """PadLayout 계산 및 셀-쉐이딩 컨디셔닝 패딩 이미지 크기가 정확해야 한다."""
    img = _make_dark_lid_and_metal_photo()
    layout = compute_pad_layout(img.width, img.height, 1024)
    assert layout.scaled_h == 1024
    assert layout.scaled_w < 1024
    assert layout.offset_y == 0 and layout.offset_x > 0

    padded, lay2 = pad_image_exact(img, 1024)
    assert padded.size == (1024, 1024)
    assert lay2 == layout

    cond, lay3 = prepare_hybrid_ai_conditioning_image(img, 1024)
    assert cond.size == (1024, 1024)
    assert lay3 == layout


def test_compose_hybrid_svg_clips_ai_layers_strips_text_and_adds_precision_layers() -> None:
    """하이브리드 합성 시 AI 시맨틱 레이어는 개별 유지되면서 실루엣 클리핑·오타 제거·정밀 선화가 결합되어야 한다."""
    img = _make_dark_lid_and_metal_photo()
    layout = compute_pad_layout(img.width, img.height, 2048)

    hybrid_svg, stats = compose_hybrid_svg(
        SAMPLE_AI_WITH_TYPOS,
        img,
        layout,
        clip_to_silhouette=True,
        strip_ai_text=True,
        add_precision_lineart=True,
    )
    root = ET.fromstring(hybrid_svg)

    assert stats["hybrid_applied"] is True
    assert stats["clipped_layers"] == 2
    assert stats["stripped_ai_texts"] == 2
    assert stats["outer_contours"] >= 1
    assert stats["markings_paths"] >= 1

    # AI 오타 텍스트는 제거되었어야 한다.
    assert "VE LRET" not in hybrid_svg
    assert "TEB PIE" not in hybrid_svg
    assert 'id="hybrid-silhouette"' in hybrid_svg

    # AI 시맨틱 레이어(upper-cover, lower-metal)가 개별 유지되고 정밀 레이어가 추가되어야 한다.
    layers = parse_svg_layers(hybrid_svg)
    layer_ids = [ly.id for ly in layers]
    assert "background" in layer_ids
    assert "upper-cover" in layer_ids
    assert "lower-metal" in layer_ids
    assert "precision-markings" in layer_ids
    assert "outline-outer" in layer_ids

    # 비배경 AI 레이어에 hybrid-silhouette clip-path가 부착되어야 한다.
    by_id = {ch.attrib.get("id"): ch for ch in root if ch.attrib.get("id")}
    assert by_id["upper-cover"].attrib.get("clip-path") == "url(#hybrid-silhouette)"
    assert by_id["lower-metal"].attrib.get("clip-path") == "url(#hybrid-silhouette)"
    assert "clip-path" not in by_id["background"].attrib

    # strip_ai_text=False면 AI의 <text>가 그대로 보존되어야 한다.
    kept_svg, kept_stats = compose_hybrid_svg(
        SAMPLE_AI_WITH_TYPOS,
        img,
        layout,
        clip_to_silhouette=True,
        strip_ai_text=False,
        add_precision_lineart=True,
    )
    assert kept_stats["stripped_ai_texts"] == 0
    assert "VE LRET" in kept_svg
