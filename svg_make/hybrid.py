"""하이브리드 AI 합성 모듈: 정밀 실루엣 클리핑 + 2단계 선화/마킹 + AI 시맨틱 채색.

Unlimited-SVG(3B VLM)의 강점인 부드러운 금속 그라디언트·의미 단위 레이어는 유지하면서,
좌표 드리프트로 생기는 외곽 밖 떠다니는 잡티·핀을 VTracer/OpenCV 정밀 실루엣 `<clipPath>`로
완전 절삭하고, AI 오타 `<text>`를 선택 제거한 뒤 정밀 외곽선·내부 구조선·고대비 마킹을
`ImageOps.pad` 역변환으로 1:1 좌표 정렬하여 합성한다.
"""

from __future__ import annotations

import copy
import io
import re
from dataclasses import dataclass
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageOps

from svg_make.layers import SVG_NS, XLINK_NS
from svg_make.preprocess import (
    _catmull_rom_closed_svg_path,
    detect_background_color,
    smooth_photo_cel_shaded,
)

ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

_SHARED_TAGS = {"defs", "style", "metadata", "title", "desc"}
_BG_IDS = {"background", "bg", "layer-background"}


@dataclass(frozen=True)
class PadLayout:
    """`ImageOps.pad(work, (resolution, resolution))`의 정확한 픽셀 배치 정보."""

    src_w: int
    src_h: int
    resolution: int
    scaled_w: int
    scaled_h: int
    offset_x: int
    offset_y: int


def compute_pad_layout(src_w: int, src_h: int, resolution: int) -> PadLayout:
    """Pillow `ImageOps.pad`와 동일한 비율/오프셋 레이아웃을 계산한다."""
    if src_w <= 0 or src_h <= 0:
        raise ValueError(f"잘못된 이미지 크기입니다: {src_w}x{src_h}")
    scale = min(resolution / float(src_w), resolution / float(src_h))
    scaled_w = max(1, int(round(src_w * scale)))
    scaled_h = max(1, int(round(src_h * scale)))
    scaled_w = min(resolution, scaled_w)
    scaled_h = min(resolution, scaled_h)
    offset_x = (resolution - scaled_w) // 2
    offset_y = (resolution - scaled_h) // 2
    return PadLayout(
        src_w=src_w,
        src_h=src_h,
        resolution=resolution,
        scaled_w=scaled_w,
        scaled_h=scaled_h,
        offset_x=offset_x,
        offset_y=offset_y,
    )


def pad_image_exact(
    image: Image.Image,
    resolution: int,
    *,
    bg_color: tuple[int, int, int] = (127, 127, 127),
) -> tuple[Image.Image, PadLayout]:
    """정확한 `PadLayout`을 기록하면서 정사각 패딩 이미지를 생성한다."""
    rgb = image.convert("RGB")
    layout = compute_pad_layout(rgb.width, rgb.height, resolution)
    resized = rgb.resize(
        (layout.scaled_w, layout.scaled_h), Image.Resampling.LANCZOS
    )
    canvas = Image.new("RGB", (resolution, resolution), bg_color)
    canvas.paste(resized, (layout.offset_x, layout.offset_y))
    return canvas, layout


def prepare_hybrid_ai_conditioning_image(
    cropped_rgb: Image.Image,
    resolution: int,
) -> tuple[Image.Image, PadLayout]:
    """AI 시맨틱 모델의 노이즈 환각을 줄이기 위해 실키 셀-쉐이딩 전처리 후 패딩한다."""
    cel, _ = smooth_photo_cel_shaded(
        cropped_rgb,
        upscale_low_res=False,
        spatial_radius=10,
        color_radius=22,
    )
    return pad_image_exact(cel, resolution, bg_color=(127, 127, 127))


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[1] if "}" in tag else tag


def _parse_viewbox(root: ET.Element) -> tuple[float, float, float, float]:
    vb = (root.attrib.get("viewBox") or "").strip()
    if vb:
        parts = re.split(r"[\s,]+", vb)
        if len(parts) == 4:
            try:
                return (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
            except ValueError:
                pass
    try:
        w = float((root.attrib.get("width") or "1024").removesuffix("px"))
        h = float((root.attrib.get("height") or "1024").removesuffix("px"))
    except ValueError:
        w, h = 1024.0, 1024.0
    return (0.0, 0.0, w, h)


def _extract_hybrid_precision_assets(
    cropped_rgb: Image.Image,
    layout: PadLayout,
    viewbox: tuple[float, float, float, float],
    *,
    bg_tolerance: float = 24.0,
    canny_low: int = 54,
    canny_high: int = 148,
    min_detail_area: int = 18,
) -> dict[str, Any]:
    """원본 크롭 이미지에서 AI viewBox와 1:1 정렬된 실루엣·구조선·고대비 마킹을 추출한다."""
    import cv2
    import vtracer

    work = cropped_rgb.convert("RGB")
    if max(work.width, work.height) < 1200:
        work = work.resize((work.width * 2, work.height * 2), Image.Resampling.LANCZOS)

    arr_rgb = np.asarray(work, dtype=np.uint8)
    h, w = arr_rgb.shape[:2]
    arr_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)

    # work (w, h) -> AI viewBox (vx, vy, vw, vh) 정확한 아핀 변환 계수
    vx, vy, vw, vh = viewbox
    tx = vx + (layout.offset_x / float(layout.resolution)) * vw
    ty = vy + (layout.offset_y / float(layout.resolution)) * vh
    sx = (layout.scaled_w / float(layout.resolution)) * (vw / float(w))
    sy = (layout.scaled_h / float(layout.resolution)) * (vh / float(h))

    # 1. 경계 Flood-Fill 기반 정밀 제품 외곽 실루엣 추출 (viewBox 좌표로 직접 변환)
    bg_rgb = np.array(detect_background_color(work), dtype=np.float32)
    diff = np.linalg.norm(arr_rgb.astype(np.float32) - bg_rgb[None, None, :], axis=2)
    is_bg_cand = (diff <= bg_tolerance).astype(np.uint8)

    flood = is_bg_cand.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for x in range(w):
        if flood[0, x] == 1:
            cv2.floodFill(flood, ff_mask, (x, 0), 2)
        if flood[h - 1, x] == 1:
            cv2.floodFill(flood, ff_mask, (x, h - 1), 2)
    for y in range(h):
        if flood[y, 0] == 1:
            cv2.floodFill(flood, ff_mask, (0, y), 2)
        if flood[y, w - 1] == 1:
            cv2.floodFill(flood, ff_mask, (w - 1, y), 2)

    fg_mask = (flood != 2).astype(np.uint8) * 255
    fg_ratio = float(np.count_nonzero(fg_mask)) / max(float(w * h), 1.0)

    outer_paths_vb: list[str] = []
    outer_band = np.zeros((h, w), dtype=np.uint8)

    if 0.01 < fg_ratio < 0.96:
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_clean = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, k_close, iterations=1)
        fg_clean = cv2.GaussianBlur(fg_clean, (5, 5), 0)
        _, fg_clean = cv2.threshold(fg_clean, 127, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(fg_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        min_outer_area = max(400.0, float(w * h) * 0.002)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(cnt)
            if area < min_outer_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw >= w - 2 and bh >= h - 2 and area > float(w * h) * 0.95:
                continue
            eps = max(0.9, float(max(w, h)) * 0.0014)
            approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2).astype(np.float64)
            if len(approx) >= 3:
                # viewBox 좌표계로 직접 베이킹하여 <clipPath>와 <g id="outline-outer">가
                # 별도 transform 없이 순수 좌표로 1:1 일치하도록 한다.
                vb_pts = np.empty_like(approx)
                vb_pts[:, 0] = tx + approx[:, 0] * sx
                vb_pts[:, 1] = ty + approx[:, 1] * sy
                d = _catmull_rom_closed_svg_path(vb_pts, tension=0.30)
                if d:
                    outer_paths_vb.append(d)
                    cv2.drawContours(outer_band, [cnt], -1, 255, thickness=5)

    # 2. 어두운 표면 위 밝은 고대비 로고/각인(예: 흑색 커버 위 흰색 TSE / DIE SOCKET) 분리 추출
    smooth = cv2.bilateralFilter(arr_bgr, d=9, sigmaColor=60, sigmaSpace=60)
    smooth = cv2.bilateralFilter(smooth, d=9, sigmaColor=50, sigmaSpace=50)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)

    # 형태학 열기(MORPH_OPEN)로 로고/글자보다 큰 반경의 바닥 표면 밝기를 추정하면
    # 굵은 흰 로고(예: TSE 삼각형) 중앙부에서도 어두운 커버 바탕(< 72)을 정확히 판별할 수 있다.
    k_open_sz = max(51, int(min(w, h) * 0.11) | 1)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open_sz, k_open_sz))
    surface_floor = cv2.morphologyEx(gray, cv2.MORPH_OPEN, k_open).astype(np.float32)
    hsv = cv2.cvtColor(arr_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    fg_eroded = cv2.erode(fg_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    bright_mark_mask = (
        (fg_eroded > 0)
        & (surface_floor < 72.0)
        & (gray.astype(np.float32) > surface_floor + 70.0)
        & (gray > 125)
        & (sat < 65)
    ).astype(np.uint8) * 255

    # 지나치게 작은 점 잡티(< 24px)와 큰 하이라이트 반사 면(> 3.5% 면적)은 제외
    max_mark_area = int(w * h * 0.035)
    n_m, lbl_m, st_m, _ = cv2.connectedComponentsWithStats(bright_mark_mask, connectivity=8)
    clean_marks = np.zeros_like(bright_mark_mask)
    mark_count = 0
    for i in range(1, n_m):
        area = int(st_m[i, cv2.CC_STAT_AREA])
        if 24 <= area <= max_mark_area:
            clean_marks[lbl_m == i] = 255
            mark_count += 1

    # 3. 내부 정밀 구조선 추출 (외곽 실루엣 띠 및 추출된 밝은 각인 영역 제외)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    balanced = clahe.apply(gray)
    b_ch, g_ch, r_ch = cv2.split(smooth)
    edges = cv2.Canny(balanced, canny_low, canny_high, L2gradient=True)
    for ch in (b_ch, g_ch, r_ch):
        edges = cv2.bitwise_or(
            edges, cv2.Canny(ch, canny_low + 10, canny_high + 20, L2gradient=True)
        )

    edges[outer_band > 0] = 0
    if mark_count > 0:
        mark_dil = cv2.dilate(
            clean_marks, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        edges[mark_dil > 0] = 0

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k3, iterations=1)
    n_e, lbl_e, st_e, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    clean_edges = np.zeros_like(closed)
    for i in range(1, n_e):
        if int(st_e[i, cv2.CC_STAT_AREA]) >= min_detail_area:
            clean_edges[lbl_e == i] = 255

    # VTracer BW 트레이싱 (내부 선화 & 밝은 각인)
    bw_cfg = vtracer.Config(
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

    detail_svg = ""
    if int(np.count_nonzero(clean_edges)) > 0:
        det_gray = 255 - clean_edges
        det_im = Image.fromarray(np.stack([det_gray] * 3, axis=-1), mode="RGB")
        buf = io.BytesIO()
        det_im.save(buf, format="PNG")
        detail_svg = bw_cfg.convert_bytes(buf.getvalue(), format="png")

    markings_svg = ""
    if mark_count > 0:
        mk_gray = 255 - clean_marks
        mk_im = Image.fromarray(np.stack([mk_gray] * 3, axis=-1), mode="RGB")
        buf_m = io.BytesIO()
        mk_im.save(buf_m, format="PNG")
        markings_svg = bw_cfg.convert_bytes(buf_m.getvalue(), format="png")

    return {
        "outer_paths_vb": outer_paths_vb,
        "detail_svg": detail_svg,
        "markings_svg": markings_svg,
        "transform": f"translate({tx:.2f} {ty:.2f}) scale({sx:.6f} {sy:.6f})",
        "fg_ratio": round(fg_ratio, 3),
        "mark_count": mark_count,
    }


def _strip_text_elements(elem: ET.Element) -> int:
    """요소 하위 모든 `<text>` 노드를 제거하고 제거 개수를 반환한다."""
    removed = 0
    for child in list(elem):
        if _local_name(child.tag) == "text":
            elem.remove(child)
            removed += 1
        else:
            removed += _strip_text_elements(child)
    return removed


def _append_traced_bw_paths(
    target_group: ET.Element,
    bw_svg_text: str,
    *,
    fill_color: str,
    transform_str: str,
) -> int:
    """VTracer 흑백 SVG의 모든 패스를 지정 색상과 정렬 변환으로 target_group에 추가한다."""
    if not bw_svg_text:
        return 0
    src_root = ET.fromstring(bw_svg_text)
    wrapper = ET.Element(f"{{{SVG_NS}}}g", {"transform": transform_str})
    path_count = 0
    for ch in list(src_root):
        if _local_name(ch.tag) in _SHARED_TAGS:
            continue
        cloned = copy.deepcopy(ch)
        for node in cloned.iter():
            tag = _local_name(node.tag)
            if tag == "path":
                path_count += 1
            fv = node.attrib.get("fill")
            if fv and fv.strip().lower() != "none":
                node.attrib["fill"] = fill_color
        wrapper.append(cloned)
    if path_count > 0:
        target_group.append(wrapper)
    return path_count


def compose_hybrid_svg(
    ai_svg_text: str,
    cropped_rgb: Image.Image,
    layout: PadLayout,
    *,
    clip_to_silhouette: bool = True,
    strip_ai_text: bool = True,
    add_precision_lineart: bool = True,
    detail_opacity: float = 0.52,
) -> tuple[str, dict[str, Any]]:
    """AI 시맨틱 SVG와 정밀 실루엣·선화·고대비 마킹을 1:1 정렬 합성한다.

    모든 AI 시맨틱 레이어는 개별 최상위 `<g id="...">`로 보존되므로
    GUI 레이어 토글과 `★` 핵심 부품 강조가 그대로 동작한다.
    """
    root = ET.fromstring(ai_svg_text)
    if _local_name(root.tag) != "svg":
        raise ValueError("AI SVG 루트 요소가 <svg>가 아닙니다.")

    viewbox = _parse_viewbox(root)
    assets = _extract_hybrid_precision_assets(cropped_rgb, layout, viewbox)
    outer_paths: list[str] = assets["outer_paths_vb"]
    transform_str: str = assets["transform"]

    # `<defs>` 확보 및 정밀 외곽 실루엣 `<clipPath id="hybrid-silhouette">` 주입
    defs_el = next((ch for ch in root if _local_name(ch.tag) == "defs"), None)
    use_clip = clip_to_silhouette and bool(outer_paths)
    if use_clip:
        if defs_el is None:
            defs_el = ET.Element(f"{{{SVG_NS}}}defs")
            root.insert(0, defs_el)
        # 기존 동명 clipPath가 있으면 교체
        for existing in list(defs_el):
            if existing.attrib.get("id") == "hybrid-silhouette":
                defs_el.remove(existing)
        cp_el = ET.SubElement(
            defs_el, f"{{{SVG_NS}}}clipPath", {"id": "hybrid-silhouette"}
        )
        for d_str in outer_paths:
            ET.SubElement(cp_el, f"{{{SVG_NS}}}path", {"d": d_str})

    stripped_texts = 0
    clipped_layers = 0

    for child in list(root):
        tag = _local_name(child.tag)
        if tag in _SHARED_TAGS:
            continue
        cid = (child.attrib.get("id") or "").strip().lower()
        if cid in _BG_IDS:
            continue

        if strip_ai_text:
            stripped_texts += _strip_text_elements(child)

        if use_clip:
            existing_clip = child.attrib.get("clip-path")
            if existing_clip:
                # 이미 최상위 레이어 자체에 clip-path가 있다면 내부 래퍼로 감싸 충돌 방지
                inner = ET.Element(f"{{{SVG_NS}}}g", {"clip-path": existing_clip})
                for sub in list(child):
                    child.remove(sub)
                    inner.append(sub)
                child.append(inner)
            child.set("clip-path", "url(#hybrid-silhouette)")
            clipped_layers += 1

    markings_paths = 0
    detail_paths = 0
    outer_count = 0

    if add_precision_lineart:
        # 1) 어두운 면 위 흰색 정밀 로고/각인 (예: TSE / DIE SOCKET)
        if assets["markings_svg"]:
            mk_grp = ET.Element(
                f"{{{SVG_NS}}}g",
                {"id": "precision-markings", "opacity": "0.95"},
            )
            markings_paths = _append_traced_bw_paths(
                mk_grp,
                assets["markings_svg"],
                fill_color="#f1f5f9",
                transform_str=transform_str,
            )
            if markings_paths > 0:
                root.append(mk_grp)

        # 2) 내부 정밀 구조선 (outline-detail -> GUI '선화 강도' 슬라이더 자동 연동!)
        if assets["detail_svg"]:
            det_grp = ET.Element(
                f"{{{SVG_NS}}}g",
                {"id": "outline-detail", "opacity": f"{detail_opacity:.2f}"},
            )
            detail_paths = _append_traced_bw_paths(
                det_grp,
                assets["detail_svg"],
                fill_color="#1e293b",
                transform_str=transform_str,
            )
            if detail_paths > 0:
                root.append(det_grp)

        # 3) 굵은 최외곽 실루엣 윤곽선 (outline-outer -> GUI '외곽선 굵기' 슬라이더 자동 연동!)
        if outer_paths:
            vb_max = max(viewbox[2], viewbox[3], 1.0)
            stroke_w = max(1.8, round(vb_max * 0.0028, 2))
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
            root.append(outer_grp)
            outer_count = len(outer_paths)

    try:
        ET.indent(root, space="  ")
    except Exception:
        pass
    out_svg = ET.tostring(root, encoding="unicode").strip() + "\n"
    return out_svg, {
        "hybrid_applied": True,
        "clipped_layers": clipped_layers,
        "stripped_ai_texts": stripped_texts,
        "markings_paths": markings_paths,
        "detail_paths": detail_paths,
        "outer_contours": outer_count,
        "fg_ratio": assets["fg_ratio"],
    }
