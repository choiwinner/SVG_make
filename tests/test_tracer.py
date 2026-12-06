"""도면 전처리 강화(자동 크롭·선명화·다크 반전) 및 VTracer 색상별 레이어 분리 테스트."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw

from svg_make.layers import parse_svg_layers
from svg_make.preprocess import (
    PreprocessOptions,
    auto_crop_image,
    detect_background_color,
    invert_dark_background,
    prepare_image_with_meta,
)
from svg_make.tracer import trace_image


def _make_dark_cad_image(path: Path) -> Path:
    """넓은 다크 배경에 초록 외곽선, 빨강 치수선, 노랑 도형이 있는 합성 AutoCAD 도면을 생성한다."""
    img = Image.new("RGB", (400, 300), (33, 40, 48))
    draw = ImageDraw.Draw(img)
    # 중앙 영역(100~300, 80~220)에만 도면 배치 -> 자동 크롭 대상
    draw.rectangle([100, 80, 260, 200], outline=(0, 255, 0), width=3)
    draw.line([100, 220, 260, 220], fill=(255, 0, 0), width=3)
    draw.rectangle([140, 110, 220, 170], outline=(255, 255, 0), width=3)
    img.save(path, format="PNG")
    return path


def test_auto_crop_and_dark_invert(tmp_path: Path) -> None:
    """넓은 다크 여백이 크롭되고 다크 배경 반전 시 순백 배경으로 정규화되어야 한다."""
    src = _make_dark_cad_image(tmp_path / "cad.png")
    with Image.open(src) as im:
        cropped, meta = auto_crop_image(im)
        assert meta["cropped"] is True
        assert cropped.width < 400 and cropped.height < 300

        inverted, did_invert = invert_dark_background(cropped)
        assert did_invert is True
        bg_after = detect_background_color(inverted)
        assert bg_after[0] >= 250 and bg_after[1] >= 250 and bg_after[2] >= 250

    out_png, pre_meta = prepare_image_with_meta(
        src,
        tmp_path / "pre.png",
        options=PreprocessOptions(
            auto_crop=True,
            enhance_lines=True,
            invert_dark_bg=True,
            upscale_low_res=True,
            pad_to_square=False,
        ),
    )
    assert out_png.is_file()
    assert pre_meta["cropped"] is True
    assert pre_meta["inverted"] is True
    assert pre_meta["upscaled"] is True


def test_vtracer_color_layer_grouping_and_drop_bg(tmp_path: Path) -> None:
    """VTracer cad_color 실행 시 유효한 viewBox SVG와 색상별 레이어가 생성되어야 한다."""
    src = _make_dark_cad_image(tmp_path / "cad.png")
    out_dir = tmp_path / "out_color"

    meta = trace_image(
        image_path=src,
        out_dir=out_dir,
        preset_name="cad_color",
        group_by_color=True,
        drop_background=False,
    )
    assert meta["status"] == "ok"
    assert meta["engine"] == "vtracer"
    assert meta["path_count"] > 0

    svg_text = (out_dir / "output.svg").read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    assert "viewBox" in root.attrib

    layers = parse_svg_layers(svg_text)
    layer_ids = {ly.id for ly in layers}
    assert "background" in layer_ids
    assert "green" in layer_ids
    assert "red" in layer_ids
    assert "yellow" in layer_ids

    # drop_background=True면 background 레이어가 제거되어야 한다.
    out_nobg = tmp_path / "out_nobg"
    trace_image(
        image_path=src,
        out_dir=out_nobg,
        preset_name="cad_color",
        group_by_color=True,
        drop_background=True,
    )
    layers_nobg = parse_svg_layers((out_nobg / "output.svg").read_text(encoding="utf-8"))
    assert "background" not in {ly.id for ly in layers_nobg}
    assert "green" in {ly.id for ly in layers_nobg}


def test_vtracer_bw_preset_auto_inverts_dark_drawing(tmp_path: Path) -> None:
    """다크 배경 도면도 cad_bw 프리셋에서 자동 반전되어 정상 흑백 선화 SVG가 생성되어야 한다."""
    src = _make_dark_cad_image(tmp_path / "cad.png")
    out_bw = tmp_path / "out_bw"
    meta = trace_image(
        image_path=src,
        out_dir=out_bw,
        preset_name="cad_bw",
        group_by_color=True,
    )
    assert meta["status"] == "ok"
    assert meta["path_count"] > 0
    assert meta["preprocess"]["inverted"] is True
    layers = parse_svg_layers((out_bw / "output.svg").read_text(encoding="utf-8"))
    assert len(layers) >= 1
    assert any(ly.shape_count > 0 for ly in layers)


def _make_synthetic_product_photo(path: Path) -> Path:
    """배경·금속 하우징·골드 칩·미세 노이즈가 섞인 합성 제품 사진을 생성한다."""
    import numpy as np

    rng = np.random.default_rng(42)
    arr = np.full((320, 320, 3), 245, dtype=np.uint8)
    # 짙은 회색 소켓 본체 + 약간의 촬영 노이즈
    arr[70:250, 60:260] = [68, 72, 76]
    noise = rng.integers(-10, 11, size=(180, 200, 3))
    arr[70:250, 60:260] = np.clip(
        arr[70:250, 60:260].astype(np.int16) + noise, 0, 255
    ).astype(np.uint8)
    # 중앙 골드 다이
    arr[120:200, 115:205] = [218, 182, 58]
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 70, 259, 249], outline=(25, 28, 30), width=3)
    draw.rectangle([115, 120, 204, 199], outline=(110, 88, 22), width=3)
    img.save(path, format="PNG")
    return path


def test_roi_crop_and_ppt_photo_and_lineart_presets(tmp_path: Path) -> None:
    """ROI 크롭, ppt_photo(스무딩+stacked), ppt_lineart(기술 선화+컬러 input 보존)가 정상 동작해야 한다."""
    src = _make_synthetic_product_photo(tmp_path / "socket.png")

    # 1. ppt_photo + ROI 크롭
    out_photo = tmp_path / "out_photo"
    meta_photo = trace_image(
        image_path=src,
        out_dir=out_photo,
        preset_name="ppt_photo",
        preprocess_options=PreprocessOptions(
            auto_crop=False,
            roi_box=(0.15, 0.15, 0.7, 0.7),
        ),
        drop_background=False,
    )
    assert meta_photo["status"] == "ok"
    assert meta_photo["preprocess"]["roi_applied"] is True
    assert meta_photo["preprocess"]["smoothed"] is True
    assert meta_photo["path_count"] > 0
    photo_layers = parse_svg_layers((out_photo / "output.svg").read_text(encoding="utf-8"))
    assert len(photo_layers) >= 1

    # 2. ppt_lineart: 선화 추출 + input.png는 원본 컬러(동일 크기) 유지
    out_line = tmp_path / "out_lineart"
    meta_line = trace_image(
        image_path=src,
        out_dir=out_line,
        preset_name="ppt_lineart",
        preprocess_options=PreprocessOptions(auto_crop=True),
    )
    assert meta_line["status"] == "ok"
    assert meta_line["preprocess"]["lineart_extracted"] is True
    assert meta_line["path_count"] > 0

    with Image.open(out_line / "input.png") as in_im:
        assert in_im.size == (meta_line["width"], meta_line["height"])
    line_layers = parse_svg_layers((out_line / "output.svg").read_text(encoding="utf-8"))
    assert any(ly.id == "lineart" for ly in line_layers)


def test_ppt_illustration_composes_cel_color_and_two_tier_outlines(tmp_path: Path) -> None:
    """ppt_illustration 프리셋은 실키 컬러 + 2단계 굵기 외곽선(outline-detail/outer)과 실루엣 클립을 생성해야 한다."""
    src = _make_synthetic_product_photo(tmp_path / "socket_illus.png")
    out_dir = tmp_path / "out_illus"
    meta = trace_image(
        image_path=src,
        out_dir=out_dir,
        preset_name="ppt_illustration",
        preprocess_options=PreprocessOptions(auto_crop=True),
        drop_background=False,
    )
    assert meta["status"] == "ok"
    assert meta["preprocess"]["cel_shaded"] is True
    assert meta["preprocess"]["lineart_extracted"] is True
    assert meta["path_count"] > 0

    svg_text = (out_dir / "output.svg").read_text(encoding="utf-8")
    assert 'id="product-silhouette"' in svg_text
    layers = parse_svg_layers(svg_text)
    layer_ids = [ly.id for ly in layers]
    assert "background" in layer_ids
    assert "color-fill" in layer_ids
    assert "outline-outer" in layer_ids

    with Image.open(out_dir / "input.png") as in_im:
        assert in_im.size == (meta["width"], meta["height"])

    # drop_background=True 시 background 레이어만 깔끔히 제외되어야 한다.
    out_nobg = tmp_path / "out_illus_nobg"
    trace_image(
        image_path=src,
        out_dir=out_nobg,
        preset_name="ppt_illustration",
        preprocess_options=PreprocessOptions(auto_crop=True),
        drop_background=True,
    )
    nobg_ids = {ly.id for ly in parse_svg_layers((out_nobg / "output.svg").read_text(encoding="utf-8"))}
    assert "background" not in nobg_ids
    assert "color-fill" in nobg_ids
    assert "outline-outer" in nobg_ids
