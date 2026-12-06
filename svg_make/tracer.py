"""VTracer(Rust) 기반 정밀 도면 · 실사 PPT 제품 일러스트 · 기술 도식 라인아트 벡터화 모듈."""

from __future__ import annotations

import colorsys
import io
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from xml.etree import ElementTree as ET

from PIL import Image

from svg_make.layers import SVG_NS, XLINK_NS, parse_svg_layers
from svg_make.postprocess import write_compare_html
from svg_make.preprocess import (
    PreprocessOptions,
    detect_background_color,
    extract_technical_lineart,
    extract_two_tier_lineart,
    prepare_image_with_meta,
    smooth_photo_cel_shaded,
)

ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)


@dataclass(frozen=True)
class TracePreset:
    """VTracer 도면 · 실사 제품 유형별 프리셋 설정."""

    name: str
    label: str
    description: str
    clustering: str  # "color-cluster" | "bw" | "watershed"
    hierarchical: str  # "cutout" | "stacked"
    mode: str  # "spline" | "polygon" | "pixel"
    filter_speckle: int
    corner_threshold: int
    color_precision: int
    layer_difference: int
    length_threshold: float
    splice_threshold: int
    optimize: int
    adaptive: bool = False
    binary_threshold: int = 180
    max_colors: int | None = None
    simplify: float | None = None
    # 실사 사진 특화 전처리 플래그
    use_edge_smooth: bool = False
    use_lineart_extract: bool = False
    use_technical_illustration: bool = False
    preserve_z_order: bool = False


TRACE_PRESETS: dict[str, TracePreset] = {
    "cad_color": TracePreset(
        name="cad_color",
        label="컬러 CAD 도면",
        description="AutoCAD·컬러 선화용 · 직각 모서리 보존 + 색상별 자동 레이어 분리",
        clustering="color-cluster",
        hierarchical="cutout",
        mode="spline",
        filter_speckle=2,
        corner_threshold=45,
        color_precision=5,
        layer_difference=24,
        length_threshold=4.0,
        splice_threshold=45,
        optimize=2,
    ),
    "cad_bw": TracePreset(
        name="cad_bw",
        label="흑백 도면 · 스캔",
        description="흑백 2D 도면·PDF 스캔용 · 미세 선·치수 숫자 정밀 추적",
        clustering="bw",
        hierarchical="cutout",
        mode="spline",
        filter_speckle=2,
        corner_threshold=45,
        color_precision=6,
        layer_difference=16,
        length_threshold=4.0,
        splice_threshold=45,
        optimize=2,
        adaptive=False,
        binary_threshold=180,
    ),
    "ppt_illustration": TracePreset(
        name="ppt_illustration",
        label="PPT 기술 일러스트 (컬러+선화)",
        description="실사 사진 → 실키 셀-쉐이딩 컬러 + 2단계 굵기 외곽선 합성 (PPT 발표·제안서 추천)",
        clustering="color-cluster",
        hierarchical="stacked",
        mode="spline",
        filter_speckle=4,
        corner_threshold=55,
        color_precision=6,
        layer_difference=18,
        length_threshold=4.0,
        splice_threshold=45,
        optimize=2,
        simplify=0.5,
        use_technical_illustration=True,
        preserve_z_order=True,
    ),
    "ppt_photo": TracePreset(
        name="ppt_photo",
        label="PPT 제품 일러스트",
        description="실사 장비·부품 사진용 · 엣지 보존 스무딩으로 노이즈 억제 + 글자/형상 유지",
        clustering="color-cluster",
        hierarchical="stacked",
        mode="spline",
        filter_speckle=4,
        corner_threshold=55,
        color_precision=6,
        layer_difference=16,
        length_threshold=4.0,
        splice_threshold=45,
        optimize=2,
        simplify=0.4,
        use_edge_smooth=True,
        preserve_z_order=True,
    ),
    "ppt_lineart": TracePreset(
        name="ppt_lineart",
        label="PPT 기술 도식 (라인아트)",
        description="실사 사진 → 매뉴얼·특허 도면 스타일 정밀 흑백 윤곽선 SVG (컨셉 제안용)",
        clustering="bw",
        hierarchical="cutout",
        mode="spline",
        filter_speckle=2,
        corner_threshold=45,
        color_precision=6,
        layer_difference=16,
        length_threshold=3.5,
        splice_threshold=45,
        optimize=2,
        binary_threshold=180,
        use_lineart_extract=True,
    ),
    "detailed_color": TracePreset(
        name="detailed_color",
        label="고디테일 컬러",
        description="복잡한 로고·컬러 일러스트용 · 세밀한 색감과 부드러운 곡선 유지",
        clustering="color-cluster",
        hierarchical="cutout",
        mode="spline",
        filter_speckle=2,
        corner_threshold=60,
        color_precision=6,
        layer_difference=16,
        length_threshold=4.0,
        splice_threshold=45,
        optimize=2,
    ),
}

_HEX_RE = re.compile(r"^#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})$")


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[1] if "}" in tag else tag


def _parse_hex_color(value: str | None) -> tuple[int, int, int] | None:
    if not value:
        return None
    m = _HEX_RE.match(value.strip())
    if not m:
        return None
    hx = m.group(1)
    if len(hx) == 3:
        hx = "".join(ch * 2 for ch in hx)
    return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))


def _color_distance(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _classify_color_bucket(
    rgb: tuple[int, int, int] | None,
    *,
    bg_rgb: tuple[int, int, int] | None = None,
    bg_tolerance: float = 34.0,
    is_bw: bool = False,
) -> str:
    """RGB 색상을 CAD 레이어용 대표 색상 버킷 이름으로 분류한다."""
    if rgb is None:
        return "other"
    if bg_rgb is not None and _color_distance(rgb, bg_rgb) <= bg_tolerance:
        return "background"
    if is_bw:
        return "lineart"

    r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if s < 0.18:
        if v < 0.22:
            return "black"
        if v > 0.85:
            return "white"
        return "gray"

    deg = h * 360.0
    if deg < 18.0 or deg >= 342.0:
        return "red"
    if deg < 45.0:
        return "orange"
    if deg < 72.0:
        return "yellow"
    if deg < 165.0:
        return "green"
    if deg < 200.0:
        return "cyan"
    if deg < 258.0:
        return "blue"
    if deg < 295.0:
        return "purple"
    return "magenta"


def _ensure_svg_viewbox(root: ET.Element, width: int, height: int) -> None:
    """반응형 뷰어·슬라이더 정렬을 위해 width/height/viewBox 속성을 보정한다."""
    if "width" not in root.attrib:
        root.attrib["width"] = str(width)
    if "height" not in root.attrib:
        root.attrib["height"] = str(height)
    if "viewBox" not in root.attrib:
        w_str = root.attrib["width"].replace("px", "").strip()
        h_str = root.attrib["height"].replace("px", "").strip()
        root.attrib["viewBox"] = f"0 0 {w_str} {h_str}"


def _count_paths(elem: ET.Element) -> int:
    return sum(1 for node in elem.iter() if _local_name(node.tag) == "path")


def _separate_stacked_background(
    root: ET.Element,
    *,
    bg_rgb: tuple[int, int, int] | None,
    drop_background: bool,
) -> tuple[str, dict[str, Any]]:
    """stacked 모드의 z-order를 보존하면서 최하단 배경 패스만 `<g id="background">`로 분리한다."""
    shared_tags = {"defs", "style", "metadata", "title", "desc"}
    shared: list[ET.Element] = []
    bg_elems: list[ET.Element] = []
    fg_elems: list[ET.Element] = []

    # stacked 모드에서는 첫 번째(최하단) 배경색 패스들만 배경이고,
    # 위쪽에 겹쳐 그려진 동일 색상은 내부 구멍/글자일 수 있으므로 연속 선두 배경만 분리한다.
    in_leading_bg = True
    for ch in list(root):
        tag = _local_name(ch.tag)
        if tag in shared_tags:
            shared.append(ch)
            continue
        rgb = _parse_hex_color(ch.attrib.get("fill"))
        is_bg = (
            in_leading_bg
            and bg_rgb is not None
            and rgb is not None
            and _color_distance(rgb, bg_rgb) <= 34.0
        )
        if is_bg:
            bg_elems.append(ch)
        else:
            in_leading_bg = False
            fg_elems.append(ch)

    new_root = ET.Element(root.tag, dict(root.attrib))
    for s in shared:
        new_root.append(s)

    layer_ids: list[str] = []
    kept_paths = 0
    if bg_elems and not drop_background:
        bg_grp = ET.Element(f"{{{SVG_NS}}}g", {"id": "background"})
        for elem in bg_elems:
            bg_grp.append(elem)
            kept_paths += _count_paths(elem)
        new_root.append(bg_grp)
        layer_ids.append("background")

    if fg_elems:
        fg_grp = ET.Element(f"{{{SVG_NS}}}g", {"id": "product"})
        for elem in fg_elems:
            fg_grp.append(elem)
            kept_paths += _count_paths(elem)
        new_root.append(fg_grp)
        layer_ids.append("product")

    try:
        ET.indent(new_root, space="  ")
    except Exception:
        pass
    out_svg = ET.tostring(new_root, encoding="unicode").strip() + "\n"
    return out_svg, {
        "path_count": kept_paths,
        "layer_count": len(layer_ids),
        "layer_ids": layer_ids,
        "grouped": True,
    }


def group_svg_by_color(
    svg_text: str,
    *,
    width: int,
    height: int,
    bg_rgb: tuple[int, int, int] | None = None,
    group_by_color: bool = True,
    drop_background: bool = False,
    is_bw: bool = False,
    preserve_z_order: bool = False,
) -> tuple[str, dict[str, Any]]:
    """VTracer SVG에 viewBox를 보장하고 색상별 `<g id="...">` 레이어로 재구성한다.

    각 `<path>`의 원본 `fill` 색상은 그대로 유지하면서, 안티앨리어싱 유사 색조만
    동일한 CAD 색상 레이어(예: `background`, `green`, `red`, `yellow`, `white`)로 묶는다.
    `preserve_z_order=True`(stacked 실사 프리셋)에서는 z-order를 유지하며 배경/제품만 분리한다.
    """
    root = ET.fromstring(svg_text)
    if _local_name(root.tag) != "svg":
        raise ValueError("VTracer 출력 루트 요소가 <svg>가 아닙니다.")
    _ensure_svg_viewbox(root, width, height)

    if preserve_z_order:
        return _separate_stacked_background(
            root, bg_rgb=bg_rgb, drop_background=drop_background
        )

    children = list(root)
    path_count = _count_paths(root)

    if not group_by_color:
        try:
            ET.indent(root, space="  ")
        except Exception:
            pass
        return ET.tostring(root, encoding="unicode").strip() + "\n", {
            "path_count": path_count,
            "layer_count": len(children),
            "grouped": False,
        }

    shared_tags = {"defs", "style", "metadata", "title", "desc"}
    shared: list[ET.Element] = []
    buckets: dict[str, list[ET.Element]] = {}

    for ch in children:
        tag = _local_name(ch.tag)
        if tag in shared_tags:
            shared.append(ch)
            continue
        rgb = _parse_hex_color(ch.attrib.get("fill"))
        bucket = _classify_color_bucket(rgb, bg_rgb=bg_rgb, is_bw=is_bw)
        if drop_background and bucket == "background":
            continue
        buckets.setdefault(bucket, []).append(ch)

    # 새 SVG 루트 재조립: 공유 요소 -> background(맨 아래) -> 주요 색상 레이어(패스 수 내림차순)
    new_root = ET.Element(root.tag, dict(root.attrib))
    for s in shared:
        new_root.append(s)

    ordered_names: list[str] = []
    if "background" in buckets:
        ordered_names.append("background")
    other_names = sorted(
        (k for k in buckets if k != "background"),
        key=lambda k: (-len(buckets[k]), k),
    )
    ordered_names.extend(other_names)

    kept_paths = 0
    for name in ordered_names:
        grp = ET.Element(f"{{{SVG_NS}}}g", {"id": name})
        for elem in buckets[name]:
            grp.append(elem)
            kept_paths += _count_paths(elem)
        new_root.append(grp)

    try:
        ET.indent(new_root, space="  ")
    except Exception:
        pass
    out_svg = ET.tostring(new_root, encoding="unicode").strip() + "\n"
    return out_svg, {
        "path_count": kept_paths,
        "layer_count": len(ordered_names),
        "layer_ids": ordered_names,
        "grouped": True,
    }


def trace_image(
    *,
    image_path: Path,
    out_dir: Path,
    preset_name: str = "cad_color",
    mode_override: str | None = None,
    filter_speckle: int | None = None,
    corner_threshold: int | None = None,
    max_colors: int | None = None,
    adaptive: bool | None = None,
    group_by_color: bool = True,
    drop_background: bool = False,
    preprocess_options: PreprocessOptions | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """단일 이미지를 VTracer로 정밀 벡터화하고 GUI/CLI 호환 출력 폴더를 생성한다."""
    import vtracer

    if preset_name not in TRACE_PRESETS:
        raise ValueError(f"지원하지 않는 트레이싱 프리셋입니다: {preset_name}")
    preset = TRACE_PRESETS[preset_name]

    out_dir.mkdir(parents=True, exist_ok=True)
    input_png_path = out_dir / "input.png"
    svg_path = out_dir / "output.svg"
    raw_path = out_dir / "raw.txt"
    run_json_path = out_dir / "run.json"

    t0 = time.perf_counter()

    base_opts = preprocess_options or PreprocessOptions(
        auto_crop=True,
        enhance_lines=True,
        invert_dark_bg=False,
        upscale_low_res=True,
        pad_to_square=False,
    )

    if preset.use_technical_illustration:
        # PPT 기술 일러스트: 비교 뷰어용 input.png에는 크롭·업스케일된 원본 컬러 사진을 유지하고,
        # 실키 셀-쉐이딩 컬러 + 내부 정밀 선화 + 굵은 외곽 실루엣 3계층을 0px 오차로 합성한다.
        trace_opts = PreprocessOptions(
            auto_crop=base_opts.auto_crop,
            enhance_lines=False,
            invert_dark_bg=False,
            upscale_low_res=False,
            edge_preserving_smooth=False,
            extract_lineart=False,
            pad_to_square=False,
            roi_box=base_opts.roi_box,
            crop_tolerance=base_opts.crop_tolerance,
            crop_margin_ratio=base_opts.crop_margin_ratio,
            crop_min_margin_px=base_opts.crop_min_margin_px,
        )
    elif preset.use_lineart_extract:
        # 라인아트 프리셋은 비교 뷰어(input.png)에 컬러 원본을 1:1 크기로 유지하고,
        # VTracer 입력 바이트에만 기술 도식 윤곽선 추출 결과를 전달한다.
        trace_opts = PreprocessOptions(
            auto_crop=base_opts.auto_crop,
            enhance_lines=False,
            invert_dark_bg=False,
            upscale_low_res=False,
            edge_preserving_smooth=False,
            extract_lineart=False,
            pad_to_square=False,
            roi_box=base_opts.roi_box,
            crop_tolerance=base_opts.crop_tolerance,
            crop_margin_ratio=base_opts.crop_margin_ratio,
            crop_min_margin_px=base_opts.crop_min_margin_px,
        )
    elif preset.use_edge_smooth:
        # 실사 제품 프리셋은 노이즈를 증폭하는 UnsharpMask 대신 엣지 보존 양방향 필터를 사용한다.
        # 저해상도 제품 사진(예: 600px)의 작은 라벨/핀 디테일이 speckle 필터에 지워지지 않도록 2배 업스케일을 기본 적용한다.
        trace_opts = PreprocessOptions(
            auto_crop=base_opts.auto_crop,
            enhance_lines=False,
            invert_dark_bg=base_opts.invert_dark_bg,
            upscale_low_res=True,
            edge_preserving_smooth=True,
            extract_lineart=False,
            pad_to_square=False,
            roi_box=base_opts.roi_box,
            crop_tolerance=base_opts.crop_tolerance,
            crop_margin_ratio=base_opts.crop_margin_ratio,
            crop_min_margin_px=base_opts.crop_min_margin_px,
        )
    else:
        trace_opts = PreprocessOptions(
            auto_crop=base_opts.auto_crop,
            enhance_lines=base_opts.enhance_lines,
            # 흑백(bw) 클러스터링은 밝은 배경 위 어두운 선을 전제로 하므로 다크 배경이면 자동 반전한다.
            invert_dark_bg=base_opts.invert_dark_bg or (preset.clustering == "bw"),
            upscale_low_res=base_opts.upscale_low_res,
            pad_to_square=False,
            roi_box=base_opts.roi_box,
            crop_tolerance=base_opts.crop_tolerance,
            crop_margin_ratio=base_opts.crop_margin_ratio,
            crop_min_margin_px=base_opts.crop_min_margin_px,
        )

    if on_progress:
        on_progress(
            {
                "stage": "preprocess",
                "message": (
                    "실키 컬러 + 2단계 외곽선 기술 일러스트 전처리 중..."
                    if preset.use_technical_illustration
                    else "실사 기술 도식 윤곽선 추출 중..."
                    if preset.use_lineart_extract
                    else "실사 엣지 보존 스무딩 전처리 중..."
                    if preset.use_edge_smooth
                    else "도면 전처리 중 (여백 크롭 · 선명화 · 해상도 보정)..."
                ),
            }
        )

    input_png, pre_meta = prepare_image_with_meta(
        image_path,
        input_png_path,
        options=trace_opts,
    )

    eff_mode = mode_override or preset.mode
    if eff_mode not in ("spline", "polygon", "pixel"):
        raise ValueError(f"지원하지 않는 곡선 모드입니다: {eff_mode}")
    eff_speckle = preset.filter_speckle if filter_speckle is None else int(filter_speckle)
    eff_corner = (
        preset.corner_threshold if corner_threshold is None else int(corner_threshold)
    )
    eff_max_colors = preset.max_colors if max_colors is None else int(max_colors)
    if eff_max_colors is not None and eff_max_colors <= 0:
        eff_max_colors = None
    eff_adaptive = preset.adaptive if adaptive is None else bool(adaptive)

    if preset.use_technical_illustration:
        with Image.open(input_png) as src_im:
            base_rgb = src_im.convert("RGB")
            cel_im, cel_info = smooth_photo_cel_shaded(
                base_rgb, upscale_low_res=True, target_min_long_side=1200
            )
            width, height = cel_im.size
            if base_rgb.size != cel_im.size:
                base_rgb = base_rgb.resize((width, height), Image.Resampling.LANCZOS)
                base_rgb.save(input_png, format="PNG")
            bg_rgb = detect_background_color(base_rgb)
            outer_paths, detail_im, tier_info = extract_two_tier_lineart(base_rgb)

        pre_meta["cel_shaded"] = True
        pre_meta["lineart_extracted"] = True
        pre_meta["upscaled"] = cel_info["upscaled"]
        pre_meta["scale_factor"] = cel_info["scale_factor"]
        pre_meta["final_size"] = [width, height]
        pre_meta["outer_contour_count"] = tier_info["outer_contour_count"]

        if on_progress:
            on_progress(
                {
                    "stage": "generating",
                    "message": f"VTracer 기술 일러스트 합성 중 (컬러+외곽선 · {width}×{height})...",
                    "elapsed": round(time.perf_counter() - t0, 2),
                }
            )

        # 1) 실키 셀-쉐이딩 컬러 레이어 트레이싱
        buf_color = io.BytesIO()
        cel_im.save(buf_color, format="PNG")
        color_cfg = vtracer.Config(
            clustering="color-cluster",
            hierarchical="stacked",
            mode=eff_mode,
            filter_speckle=eff_speckle,
            corner_threshold=eff_corner,
            color_precision=preset.color_precision,
            layer_difference=preset.layer_difference,
            length_threshold=preset.length_threshold,
            splice_threshold=preset.splice_threshold,
            optimize=preset.optimize,
            max_colors=eff_max_colors,
            simplify=preset.simplify,
        )
        color_svg_raw = color_cfg.convert_bytes(buf_color.getvalue(), format="png")

        # 2) 내부 정밀 구조선 레이어 트레이싱
        buf_det = io.BytesIO()
        detail_im.save(buf_det, format="PNG")
        det_cfg = vtracer.Config(
            clustering="bw",
            hierarchical="cutout",
            mode="spline",
            filter_speckle=2,
            corner_threshold=45,
            color_precision=6,
            layer_difference=16,
            length_threshold=3.5,
            splice_threshold=45,
            optimize=2,
            binary_threshold=180,
        )
        det_svg_raw = det_cfg.convert_bytes(buf_det.getvalue(), format="png")

        # 3) 4계층 조립: defs(silhouette clipPath) / background / color-fill / outline-detail / outline-outer
        c_root = ET.fromstring(color_svg_raw)
        d_root = ET.fromstring(det_svg_raw)
        out_root = ET.Element(
            f"{{{SVG_NS}}}svg",
            {"width": str(width), "height": str(height), "viewBox": f"0 0 {width} {height}"},
        )

        defs_el: ET.Element | None = None
        if outer_paths:
            defs_el = ET.SubElement(out_root, f"{{{SVG_NS}}}defs")
            cp_el = ET.SubElement(defs_el, f"{{{SVG_NS}}}clipPath", {"id": "product-silhouette"})
            for d_str in outer_paths:
                ET.SubElement(cp_el, f"{{{SVG_NS}}}path", {"d": d_str})

        bg_grp = ET.Element(f"{{{SVG_NS}}}g", {"id": "background"})
        fill_attrs: dict[str, str] = {"id": "color-fill"}
        if outer_paths:
            fill_attrs["clip-path"] = "url(#product-silhouette)"
        fill_grp = ET.Element(f"{{{SVG_NS}}}g", fill_attrs)

        in_leading_bg = True
        for ch in list(c_root):
            tag = _local_name(ch.tag)
            if tag in {"defs", "style", "metadata", "title", "desc"}:
                out_root.append(ch)
                continue
            rgb = _parse_hex_color(ch.attrib.get("fill"))
            is_bg = (
                in_leading_bg
                and rgb is not None
                and _color_distance(rgb, bg_rgb) <= 34.0
            )
            if is_bg:
                bg_grp.append(ch)
            else:
                in_leading_bg = False
                fill_grp.append(ch)

        # VTracer stacked가 본체 색을 최하단 패스로 놓는 경우(예: 밝은 회색 장비 T5833)에도
        # 실루엣 클리핑이 적용되어 있으므로 깔끔한 단색 background 레이어를 보장한다.
        if len(bg_grp) == 0 and outer_paths:
            bg_hex = f"#{bg_rgb[0]:02X}{bg_rgb[1]:02X}{bg_rgb[2]:02X}"
            ET.SubElement(
                bg_grp,
                f"{{{SVG_NS}}}rect",
                {"x": "0", "y": "0", "width": str(width), "height": str(height), "fill": bg_hex},
            )

        layer_ids: list[str] = []
        if len(bg_grp) and not drop_background:
            out_root.append(bg_grp)
            layer_ids.append("background")
        if len(fill_grp):
            out_root.append(fill_grp)
            layer_ids.append("color-fill")

        det_grp = ET.Element(
            f"{{{SVG_NS}}}g",
            {"id": "outline-detail", "opacity": "0.55"},
        )
        for ch in list(d_root):
            if _local_name(ch.tag) in {"defs", "style", "metadata", "title", "desc"}:
                continue
            for node in ch.iter():
                fill_val = node.attrib.get("fill")
                if fill_val and fill_val.strip().lower() != "none":
                    node.attrib["fill"] = "#1e293b"
            det_grp.append(ch)
        if _count_paths(det_grp) > 0:
            out_root.append(det_grp)
            layer_ids.append("outline-detail")

        if outer_paths:
            stroke_w = max(1.8, round(max(width, height) * 0.0030, 2))
            outer_grp = ET.Element(
                f"{{{SVG_NS}}}g",
                {
                    "id": "outline-outer",
                    "fill": "none",
                    "stroke": "#0f172a",
                    "stroke-width": f"{stroke_w}",
                    "stroke-linejoin": "round",
                    "stroke-linecap": "round",
                    "opacity": "0.92",
                },
            )
            for d_str in outer_paths:
                ET.SubElement(outer_grp, f"{{{SVG_NS}}}path", {"d": d_str})
            out_root.append(outer_grp)
            layer_ids.append("outline-outer")

        try:
            ET.indent(out_root, space="  ")
        except Exception:
            pass
        final_svg = ET.tostring(out_root, encoding="unicode").strip() + "\n"
        group_meta = {
            "path_count": _count_paths(out_root),
            "layer_count": len(layer_ids),
            "layer_ids": layer_ids,
            "grouped": True,
        }
    else:
        if preset.use_lineart_extract:
            with Image.open(input_png) as src_im:
                lineart_im, la_info = extract_technical_lineart(src_im)
                width, height = lineart_im.size
                # 비교 슬라이더 1:1 정렬을 위해 input.png도 동일 해상도로 맞춘다.
                if src_im.size != lineart_im.size:
                    src_im.resize((width, height), Image.Resampling.LANCZOS).save(
                        input_png, format="PNG"
                    )
            pre_meta["lineart_extracted"] = True
            pre_meta["upscaled"] = la_info["upscaled"]
            pre_meta["scale_factor"] = la_info["scale_factor"]
            pre_meta["final_size"] = [width, height]
            buf = io.BytesIO()
            lineart_im.save(buf, format="PNG")
            trace_bytes = buf.getvalue()
            bg_rgb = (255, 255, 255)
        else:
            with Image.open(input_png) as im:
                width, height = im.size
                bg_rgb = detect_background_color(im)
            trace_bytes = input_png.read_bytes()

        if on_progress:
            on_progress(
                {
                    "stage": "generating",
                    "message": f"VTracer 정밀 벡터화 중 ({preset.label} · {width}×{height})...",
                    "elapsed": round(time.perf_counter() - t0, 2),
                }
            )

        eff_hier = (
            preset.hierarchical
            if preset.preserve_z_order
            else ("cutout" if group_by_color else preset.hierarchical)
        )

        cfg = vtracer.Config(
            clustering=preset.clustering,
            hierarchical=eff_hier,
            mode=eff_mode,
            filter_speckle=eff_speckle,
            corner_threshold=eff_corner,
            color_precision=preset.color_precision,
            layer_difference=preset.layer_difference,
            length_threshold=preset.length_threshold,
            splice_threshold=preset.splice_threshold,
            optimize=preset.optimize,
            adaptive=eff_adaptive,
            binary_threshold=preset.binary_threshold,
            max_colors=eff_max_colors,
            simplify=preset.simplify,
        )

        raw_svg = cfg.convert_bytes(trace_bytes, format="png")
        final_svg, group_meta = group_svg_by_color(
            raw_svg,
            width=width,
            height=height,
            bg_rgb=bg_rgb,
            group_by_color=group_by_color,
            drop_background=drop_background,
            is_bw=(preset.clustering == "bw"),
            preserve_z_order=preset.preserve_z_order,
        )

    # 최종 XML/레이어 파싱 검증
    layers = parse_svg_layers(final_svg)
    svg_path.write_text(final_svg, encoding="utf-8")
    raw_path.write_text(final_svg, encoding="utf-8")
    write_compare_html(out_dir, title=f"{image_path.name} → SVG 비교 (VTracer)")

    elapsed = time.perf_counter() - t0
    run_meta: dict[str, Any] = {
        "engine": "vtracer",
        "trace_preset": preset.name,
        "trace_mode": eff_mode,
        "clustering": preset.clustering,
        "filter_speckle": eff_speckle,
        "corner_threshold": eff_corner,
        "max_colors": eff_max_colors,
        "group_by_color": group_by_color,
        "drop_background": drop_background,
        "input_image": str(image_path),
        "output_dir": str(out_dir),
        "profile": "VTracer",
        "quant": preset.name,
        "resolution": max(width, height),
        "width": width,
        "height": height,
        "new_tokens": 0,
        "path_count": group_meta["path_count"],
        "layer_count": len(layers),
        "seconds": round(elapsed, 2),
        "tokens_per_sec": 0.0,
        "peak_alloc_gb": 0.0,
        "peak_reserved_gb": 0.0,
        "total_vram_gb": 0.0,
        "sysmem_warning": False,
        "preprocess": pre_meta,
        "status": "ok",
        "error": None,
        "vtracer": getattr(vtracer, "__version__", "1.0.0"),
    }
    run_json_path.write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return run_meta
