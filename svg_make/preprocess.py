"""이미지 전처리 모듈 (EXIF 보정, 알파 합성, ROI 크롭, 자동 여백 크롭, 엣지 보존 스무딩, 기술 도식 라인아트, 다크 배경 반전)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


@dataclass(frozen=True)
class PreprocessOptions:
    """도면 및 실사 제품 이미지 전처리 옵션."""

    auto_crop: bool = False
    enhance_lines: bool = False
    invert_dark_bg: bool = False
    upscale_low_res: bool = False
    pad_to_square: bool = True
    # 실사 사진용 엣지 보존 스무딩(금속 노이즈·JPEG 잡티 제거, 글자/외곽선 보존)
    edge_preserving_smooth: bool = False
    # 실사 사진 → 매뉴얼/특허 도면 스타일 흑백 기술 도식 라인아트 추출
    extract_lineart: bool = False
    # 정규화 ROI 크롭 영역 (x, y, w, h) ∈ [0.0, 1.0]
    roi_box: tuple[float, float, float, float] | None = None
    crop_tolerance: int = 18
    crop_margin_ratio: float = 0.02
    crop_min_margin_px: int = 12


def flatten_alpha(image: Image.Image) -> Image.Image:
    """투명 픽셀이 검게 변하지 않도록 흰색 배경 위에 합성하여 RGB로 변환한다."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def crop_roi_image(
    image: Image.Image,
    roi_box: tuple[float, float, float, float],
) -> tuple[Image.Image, dict[str, Any]]:
    """정규화 좌표 (x, y, w, h)에 해당하는 관심 영역(ROI)을 크롭한다."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    rx, ry, rw, rh = roi_box
    x0 = max(0, min(w - 1, int(round(rx * w))))
    y0 = max(0, min(h - 1, int(round(ry * h))))
    x1 = max(x0 + 1, min(w, int(round((rx + rw) * w))))
    y1 = max(y0 + 1, min(h, int(round((ry + rh) * h))))
    if (x1 - x0) < 8 or (y1 - y0) < 8:
        return rgb, {"roi_applied": False, "orig_size": [w, h], "new_size": [w, h]}
    cropped = rgb.crop((x0, y0, x1, y1))
    return cropped, {
        "roi_applied": True,
        "orig_size": [w, h],
        "roi_px": [x0, y0, x1, y1],
        "new_size": [x1 - x0, y1 - y0],
    }


def detect_background_color(image: Image.Image) -> tuple[int, int, int]:
    """이미지 네 변의 외곽 픽셀 중앙값으로 배경 RGB 색상을 추정한다."""
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    band = max(1, min(4, h // 10 or 1, w // 10 or 1))
    edges = np.concatenate(
        [
            arr[:band, :, :].reshape(-1, 3),
            arr[-band:, :, :].reshape(-1, 3),
            arr[:, :band, :].reshape(-1, 3),
            arr[:, -band:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    med = np.median(edges, axis=0)
    return (int(round(float(med[0]))), int(round(float(med[1]))), int(round(float(med[2]))))


def is_dark_background(bg_rgb: tuple[int, int, int], threshold: float = 85.0) -> bool:
    """추정된 배경색이 AutoCAD 다크 화면처럼 어두운 배경인지 판별한다."""
    r, g, b = bg_rgb
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return luminance < threshold


def auto_crop_image(
    image: Image.Image,
    *,
    tolerance: int = 18,
    margin_ratio: float = 0.02,
    min_margin_px: int = 12,
) -> tuple[Image.Image, dict[str, Any]]:
    """단색/다크 여백을 자동 감지해 도면 본체만 꽉 차도록 크롭한다."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    bg = detect_background_color(rgb)
    arr = np.asarray(rgb, dtype=np.int16)
    bg_arr = np.array(bg, dtype=np.int16)

    diff = np.max(np.abs(arr - bg_arr), axis=-1)
    mask = diff > tolerance
    if not np.any(mask):
        return rgb, {"cropped": False, "bg_rgb": list(bg), "orig_size": [w, h], "new_size": [w, h]}

    ys, xs = np.nonzero(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1

    pad = max(min_margin_px, int(max(w, h) * margin_ratio))
    cx0 = max(0, x0 - pad)
    cy0 = max(0, y0 - pad)
    cx1 = min(w, x1 + pad)
    cy1 = min(h, y1 + pad)

    nw, nh = cx1 - cx0, cy1 - cy0
    # 여백이 거의 없는 이미지(96% 이상이 본체)면 불필요한 크롭을 생략
    if (nw * nh) / max(w * h, 1) >= 0.96:
        return rgb, {"cropped": False, "bg_rgb": list(bg), "orig_size": [w, h], "new_size": [w, h]}

    cropped = rgb.crop((cx0, cy0, cx1, cy1))
    return cropped, {
        "cropped": True,
        "bg_rgb": list(bg),
        "orig_size": [w, h],
        "crop_box": [cx0, cy0, cx1, cy1],
        "new_size": [nw, nh],
    }


def invert_dark_background(image: Image.Image) -> tuple[Image.Image, bool]:
    """어두운 배경(AutoCAD 다크 화면 등)이면 흰 배경·고대비 선으로 반전한다."""
    rgb = image.convert("RGB")
    bg = detect_background_color(rgb)
    if not is_dark_background(bg):
        return rgb, False

    arr = np.asarray(rgb, dtype=np.float32)
    inv = 255.0 - arr
    # 반전된 배경색(예: #22292f -> #ddd6d0)을 순백(#ffffff)에 맞춰 화이트 포인트 정규화
    bg_inv = np.maximum(255.0 - np.array(bg, dtype=np.float32), 1.0)
    scaled = np.clip(inv * (255.0 / bg_inv), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(scaled, mode="RGB"), True


def smooth_photo_preserve_edges(
    image: Image.Image,
    *,
    upscale_low_res: bool = True,
    target_min_long_side: int = 1200,
    passes: int = 2,
    d: int = 9,
    sigma_color: float = 55.0,
    sigma_space: float = 55.0,
) -> tuple[Image.Image, dict[str, Any]]:
    """실사 사진의 금속 결·JPEG 노이즈만 제거하고 글자·외곽선은 선명하게 보존한다."""
    import cv2

    rgb = image.convert("RGB")
    w, h = rgb.size
    upscaled = False
    scale_factor = 1

    if upscale_low_res and max(w, h) < target_min_long_side:
        scale_factor = 2
        rgb = rgb.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
        upscaled = True

    arr_bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    out = arr_bgr
    for _ in range(max(1, passes)):
        out = cv2.bilateralFilter(out, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)

    out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    result = Image.fromarray(out_rgb, mode="RGB")
    return result, {
        "smoothed": True,
        "upscaled": upscaled,
        "scale_factor": scale_factor,
        "size": list(result.size),
    }


def extract_technical_lineart(
    image: Image.Image,
    *,
    target_min_long_side: int = 1400,
    canny_low: int = 45,
    canny_high: int = 130,
    min_component_area: int = 14,
) -> tuple[Image.Image, dict[str, Any]]:
    """실사 장비·부품 사진에서 조명/질감을 걷어내고 매뉴얼·특허 도면 스타일의 흑백 라인아트를 추출한다."""
    import cv2

    rgb = image.convert("RGB")
    w, h = rgb.size
    upscaled = False
    scale_factor = 1
    if max(w, h) < target_min_long_side:
        scale_factor = 2
        rgb = rgb.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
        upscaled = True

    arr_bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    # 2단계 양방향 필터로 브러시드 메탈 결·표면 반사 노이즈를 먼저 억제한 뒤 윤곽선을 추출
    smooth = cv2.bilateralFilter(arr_bgr, d=9, sigmaColor=65, sigmaSpace=65)
    smooth = cv2.bilateralFilter(smooth, d=9, sigmaColor=55, sigmaSpace=55)

    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    balanced = clahe.apply(gray)

    # RGB 채널별 Canny 최대값을 합산해 밝기는 비슷하지만 색이 다른 경계(예: 금색 칩 vs 금속)도 보존
    b_ch, g_ch, r_ch = cv2.split(smooth)
    edges = cv2.Canny(balanced, canny_low, canny_high, L2gradient=True)
    for ch in (b_ch, g_ch, r_ch):
        ch_edge = cv2.Canny(ch, canny_low + 10, canny_high + 20, L2gradient=True)
        edges = cv2.bitwise_or(edges, ch_edge)

    # 미세 끊김 연결(닫힘) 후 고립된 점 잡티(면적 < min_component_area) 제거
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    cleaned = np.zeros_like(closed)
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_component_area:
            cleaned[labels == lbl] = 255

    # 순백 배경 위 선명한 검정 선화(RGB)로 변환
    lineart_gray = 255 - cleaned
    lineart_rgb = np.stack([lineart_gray, lineart_gray, lineart_gray], axis=-1)
    result = Image.fromarray(lineart_rgb, mode="RGB")
    return result, {
        "lineart_extracted": True,
        "upscaled": upscaled,
        "scale_factor": scale_factor,
        "size": list(result.size),
    }


def _catmull_rom_closed_svg_path(pts: np.ndarray, tension: float = 0.30) -> str:
    """닫힌 폴리곤 꼭짓점을 모서리 보존 + 오버슈트 방지 Cubic Bezier SVG 경로로 변환한다."""
    n = len(pts)
    if n < 3:
        return ""
    p = pts.astype(np.float64)
    parts = [f"M{p[0, 0]:.1f} {p[0, 1]:.1f}"]
    for i in range(n):
        p0 = p[(i - 1) % n]
        p1 = p[i]
        p2 = p[(i + 1) % n]
        p3 = p[(i + 2) % n]

        v1 = p1 - p0
        v2 = p2 - p1
        v3 = p3 - p2
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        n3 = float(np.linalg.norm(v3))

        # 약 50도 이상 꺾이는 직각·날카로운 모서리(장비 캐비닛, 소켓 코너 등)는
        # 탄젠트 장력을 0으로 낮춰 곡선 튐(overshoot)을 원천 방지한다.
        t1 = tension
        t2 = tension
        if n1 > 1e-3 and n2 > 1e-3:
            cos1 = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            if cos1 < 0.65:
                t1 = 0.0
        if n2 > 1e-3 and n3 > 1e-3:
            cos2 = float(np.clip(np.dot(v2, v3) / (n2 * n3), -1.0, 1.0))
            if cos2 < 0.65:
                t2 = 0.0

        h1 = (p2 - p0) * (t1 / 3.0)
        h2 = (p3 - p1) * (t2 / 3.0)
        max_handle = n2 * 0.35
        h1_len = float(np.linalg.norm(h1))
        h2_len = float(np.linalg.norm(h2))
        if h1_len > max_handle and h1_len > 1e-6:
            h1 = h1 * (max_handle / h1_len)
        if h2_len > max_handle and h2_len > 1e-6:
            h2 = h2 * (max_handle / h2_len)

        c1 = p1 + h1
        c2 = p2 - h2
        parts.append(
            f"C{c1[0]:.1f} {c1[1]:.1f} {c2[0]:.1f} {c2[1]:.1f} {p2[0]:.1f} {p2[1]:.1f}"
        )
    parts.append("Z")
    return "".join(parts)


def smooth_photo_cel_shaded(
    image: Image.Image,
    *,
    upscale_low_res: bool = True,
    target_min_long_side: int = 1200,
    spatial_radius: int = 11,
    color_radius: int = 24,
) -> tuple[Image.Image, dict[str, Any]]:
    """Mean-Shift + 양방향 필터로 사진 질감을 매끈한 기술 일러스트용 셀-쉐이딩 면으로 다듬는다."""
    import cv2

    rgb = image.convert("RGB")
    w, h = rgb.size
    upscaled = False
    scale_factor = 1
    if upscale_low_res and max(w, h) < target_min_long_side:
        scale_factor = 2
        rgb = rgb.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
        upscaled = True

    arr_bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ms = cv2.pyrMeanShiftFiltering(
        arr_bgr, sp=spatial_radius, sr=color_radius, maxLevel=1
    )
    polished = cv2.bilateralFilter(ms, d=7, sigmaColor=36, sigmaSpace=36)
    result = Image.fromarray(cv2.cvtColor(polished, cv2.COLOR_BGR2RGB), mode="RGB")
    return result, {
        "cel_shaded": True,
        "upscaled": upscaled,
        "scale_factor": scale_factor,
        "size": list(result.size),
    }


def extract_two_tier_lineart(
    image: Image.Image,
    *,
    bg_tolerance: float = 24.0,
    canny_low: int = 52,
    canny_high: int = 145,
    min_detail_area: int = 18,
) -> tuple[list[str], Image.Image, dict[str, Any]]:
    """2단계 선 굵기 위계(최외곽 실루엣 곡선 + 내부 정밀 구조선)를 동일 픽셀 격자에서 추출한다.

    Returns:
        `(outer_svg_paths, detail_lineart_rgb, info)` 튜플.
    """
    import cv2

    rgb_img = image.convert("RGB")
    arr_rgb = np.asarray(rgb_img, dtype=np.uint8)
    h, w = arr_rgb.shape[:2]
    arr_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)

    # 1. 테두리 기반 배경색 + 경계 Flood-Fill로 제품 외부 배경만 정확히 분리 (내부 흰 글자/하이라이트 보호)
    bg_rgb = np.array(detect_background_color(rgb_img), dtype=np.float32)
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

    outer_paths: list[str] = []
    outer_band = np.zeros((h, w), dtype=np.uint8)

    # 배경이 거의 없는 풀-블리드 사진(fg_ratio > 0.96)은 인위적인 캔버스 사각 테두리를 그리지 않는다.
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
            approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
            if len(approx) >= 3:
                d = _catmull_rom_closed_svg_path(approx, tension=0.30)
                if d:
                    outer_paths.append(d)
                    cv2.drawContours(outer_band, [cnt], -1, 255, thickness=5)

    # 2. 내부 정밀 구조선 추출 (외곽 실루엣 띠를 제외해 2단계 선 위계를 깔끔히 분리)
    smooth = cv2.bilateralFilter(arr_bgr, d=9, sigmaColor=65, sigmaSpace=65)
    smooth = cv2.bilateralFilter(smooth, d=9, sigmaColor=55, sigmaSpace=55)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    balanced = clahe.apply(gray)

    b_ch, g_ch, r_ch = cv2.split(smooth)
    edges = cv2.Canny(balanced, canny_low, canny_high, L2gradient=True)
    for ch in (b_ch, g_ch, r_ch):
        ch_edge = cv2.Canny(ch, canny_low + 10, canny_high + 20, L2gradient=True)
        edges = cv2.bitwise_or(edges, ch_edge)

    edges[outer_band > 0] = 0

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k3, iterations=1)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    cleaned = np.zeros_like(closed)
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_detail_area:
            cleaned[labels == lbl] = 255

    lineart_gray = 255 - cleaned
    detail_rgb = Image.fromarray(
        np.stack([lineart_gray, lineart_gray, lineart_gray], axis=-1),
        mode="RGB",
    )
    return outer_paths, detail_rgb, {
        "outer_contour_count": len(outer_paths),
        "fg_ratio": round(fg_ratio, 3),
        "size": [w, h],
    }


def enhance_drawing_lines(
    image: Image.Image,
    *,
    upscale_low_res: bool = False,
    target_min_long_side: int = 1600,
) -> tuple[Image.Image, dict[str, Any]]:
    """저해상도 도면의 1px 선이 뭉개지지 않도록 선명화 및 선택적 2배 업스케일을 적용한다."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    upscaled = False
    scale_factor = 1

    if upscale_low_res and max(w, h) < target_min_long_side:
        scale_factor = 2
        # 순수 비-안티앨리어싱 비트맵(고유 색상 64개 이하)은 NEAREST로 1px 선을 2px 직각선으로 유지
        colors = rgb.getcolors(maxcolors=65)
        if colors is not None:
            rgb = rgb.resize((w * 2, h * 2), Image.Resampling.NEAREST)
        else:
            rgb = rgb.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
            rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.0, percent=150, threshold=3))
        upscaled = True
    else:
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.2, percent=145, threshold=3))
        rgb = ImageEnhance.Contrast(rgb).enhance(1.12)

    return rgb, {"upscaled": upscaled, "scale_factor": scale_factor, "size": list(rgb.size)}


def prepare_image_with_meta(
    image_path: str | Path,
    output_path: str | Path,
    resolution: int = 2048,
    *,
    options: PreprocessOptions | None = None,
) -> tuple[Path, dict[str, Any]]:
    """이미지를 전처리하여 PNG로 저장하고 적용된 전처리 메타데이터를 함께 반환한다."""
    opts = options or PreprocessOptions()
    src = Path(image_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {
        "auto_crop": opts.auto_crop,
        "enhance_lines": opts.enhance_lines,
        "invert_dark_bg": opts.invert_dark_bg,
        "upscale_low_res": opts.upscale_low_res,
        "edge_preserving_smooth": opts.edge_preserving_smooth,
        "extract_lineart": opts.extract_lineart,
        "pad_to_square": opts.pad_to_square,
        "roi_applied": False,
        "cropped": False,
        "inverted": False,
        "upscaled": False,
        "smoothed": False,
        "lineart_extracted": False,
    }

    with Image.open(src) as img:
        transposed = ImageOps.exif_transpose(img)
        work = flatten_alpha(transposed)
        meta["orig_size"] = list(work.size)

        if opts.roi_box is not None:
            work, roi_info = crop_roi_image(work, opts.roi_box)
            meta["roi_applied"] = roi_info["roi_applied"]
            if roi_info["roi_applied"]:
                meta["roi_px"] = roi_info["roi_px"]

        meta["bg_rgb"] = list(detect_background_color(work))
        meta["dark_bg_detected"] = is_dark_background(tuple(meta["bg_rgb"]))

        if opts.auto_crop:
            work, crop_info = auto_crop_image(
                work,
                tolerance=opts.crop_tolerance,
                margin_ratio=opts.crop_margin_ratio,
                min_margin_px=opts.crop_min_margin_px,
            )
            meta["cropped"] = crop_info["cropped"]
            if crop_info["cropped"]:
                meta["crop_box"] = crop_info["crop_box"]

        if opts.invert_dark_bg:
            work, inverted = invert_dark_background(work)
            meta["inverted"] = inverted

        # 전처리 경로 분기: 기술 도식 라인아트 > 실사 엣지보존 스무딩 > 도면 선 선명화
        if opts.extract_lineart:
            work, la_info = extract_technical_lineart(work)
            meta["lineart_extracted"] = la_info["lineart_extracted"]
            meta["upscaled"] = la_info["upscaled"]
            meta["scale_factor"] = la_info["scale_factor"]
        elif opts.edge_preserving_smooth:
            work, sm_info = smooth_photo_preserve_edges(
                work,
                upscale_low_res=opts.upscale_low_res,
            )
            meta["smoothed"] = sm_info["smoothed"]
            meta["upscaled"] = sm_info["upscaled"]
            meta["scale_factor"] = sm_info["scale_factor"]
        elif opts.enhance_lines or opts.upscale_low_res:
            work, enh_info = enhance_drawing_lines(
                work,
                upscale_low_res=opts.upscale_low_res,
            )
            meta["upscaled"] = enh_info["upscaled"]
            meta["scale_factor"] = enh_info["scale_factor"]

        if opts.pad_to_square:
            resample = (
                Image.Resampling.LANCZOS
                if (opts.enhance_lines or opts.edge_preserving_smooth)
                else Image.Resampling.BICUBIC
            )
            final = ImageOps.pad(
                work,
                (resolution, resolution),
                method=resample,
                color=(127, 127, 127),
            )
        else:
            final = work

        meta["final_size"] = list(final.size)
        final.save(dst, format="PNG")

    return dst, meta


def prepare_image(
    image_path: str | Path,
    output_path: str | Path,
    resolution: int = 2048,
    *,
    options: PreprocessOptions | None = None,
) -> Path:
    """원본 infer_hf.py와 호환되는 전처리 진입점 (기존 호출과 100% 하위 호환)."""
    dst, _ = prepare_image_with_meta(
        image_path,
        output_path,
        resolution=resolution,
        options=options,
    )
    return dst
