"""PowerPoint(PPT) 호환 SVG 정리(Sanitizer) 모듈.

PowerPoint의 '도형으로 변환(Convert to Shapes)' 및 삽입 렌더링에서
깨지거나 누락되기 쉬운 `<use>` 참조와 `<pattern>` 채우기를
표준 도형/단색 구조로 안전하게 변환한다.
"""

from __future__ import annotations

import copy
import re
from typing import Any
from xml.etree import ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

_URL_REF_RE = re.compile(r"url\(\s*['\"]?#([^'\")\s]+)['\"]?\s*\)")
_SHARED_TAGS = {"defs", "style", "metadata", "title", "desc"}
_LEAF_SHAPE_TAGS = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line"}
_PRUNABLE_DEF_TAGS = _LEAF_SHAPE_TAGS | {"g", "symbol"}
_BG_IDS = {"background", "bg", "layer-background"}
_USE_SKIP_ATTRS = {
    "href",
    f"{{{XLINK_NS}}}href",
    "x",
    "y",
    "width",
    "height",
    "transform",
}


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _make_tag(root: ET.Element, local: str) -> str:
    if root.tag.startswith("{") and "}" in root.tag:
        ns = root.tag.split("}", 1)[0][1:]
        return f"{{{ns}}}{local}"
    return local


def _strip_ids(elem: ET.Element) -> None:
    """복제된 하위 트리의 id 속성을 제거하여 중복 XML ID를 방지한다."""
    for node in elem.iter():
        node.attrib.pop("id", None)


def _is_zero_length(val: str | None) -> bool:
    if val is None:
        return True
    cleaned = val.strip().lower().removesuffix("px")
    if not cleaned:
        return True
    try:
        return abs(float(cleaned)) < 1e-9
    except ValueError:
        return False


def _parse_opacity(val: str | None, default: float = 1.0) -> float:
    if val is None:
        return default
    try:
        return max(0.0, min(1.0, float(val.strip())))
    except ValueError:
        return default


def _extract_style_prop(style_text: str, prop: str) -> str | None:
    for part in style_text.split(";"):
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        if k.strip().lower() == prop.lower():
            return v.strip()
    return None


def _is_usable_color(val: str | None) -> bool:
    if not val:
        return False
    low = val.strip().lower()
    if low in ("", "none", "transparent", "inherit", "currentcolor"):
        return False
    if low.startswith("url("):
        return False
    return True


def _analyze_pattern(pat: ET.Element) -> dict[str, Any]:
    """`<pattern>` 내부를 분석하여 PPT용 안전 대체 색 또는 오버레이 여부를 판단한다."""
    solid_fills: list[tuple[str, float]] = []
    strokes: list[tuple[str, float]] = []

    for node in pat.iter():
        if node is pat:
            continue
        tag = _local_name(node.tag)
        if tag not in _LEAF_SHAPE_TAGS:
            continue

        style = node.attrib.get("style", "")
        fill = node.attrib.get("fill") or _extract_style_prop(style, "fill")
        stroke = node.attrib.get("stroke") or _extract_style_prop(style, "stroke")
        base_op = _parse_opacity(
            node.attrib.get("opacity") or _extract_style_prop(style, "opacity"), 1.0
        )
        fill_op = base_op * _parse_opacity(
            node.attrib.get("fill-opacity")
            or _extract_style_prop(style, "fill-opacity"),
            1.0,
        )
        stroke_op = base_op * _parse_opacity(
            node.attrib.get("stroke-opacity")
            or _extract_style_prop(style, "stroke-opacity"),
            1.0,
        )

        # SVG 기본 fill은 black이지만, stroke만 명시된 열린 path/line은 텍스처 해칭선으로 취급
        if _is_usable_color(fill):
            solid_fills.append((fill.strip(), fill_op))
        if _is_usable_color(stroke):
            strokes.append((stroke.strip(), stroke_op))

    if solid_fills:
        color, op = solid_fills[0]
        return {"kind": "solid", "color": color, "opacity": round(op, 3)}

    if strokes:
        max_op = max(op for _, op in strokes)
        # 투명도가 낮은 미세 질감 오버레이(예: metalGrain/caseGrain)는 단색 사각형으로
        # 덮으면 하부 그라디언트를 가리므로 안전하게 투명(none) 처리한다.
        if max_op <= 0.45:
            return {"kind": "overlay_grain", "color": None, "opacity": 0.0}
        color, op = strokes[0]
        return {"kind": "hatch", "color": color, "opacity": round(min(op, 0.35), 3)}

    return {"kind": "solid", "color": "#94a3b8", "opacity": 0.25}


def _build_id_map(root: ET.Element) -> dict[str, ET.Element]:
    """문서 내 ID -> Element 매핑을 구축한다(`<defs>` 우선)."""
    id_map: dict[str, ET.Element] = {}
    for elem in root.iter():
        if _local_name(elem.tag) == "defs":
            for desc in elem.iter():
                eid = desc.attrib.get("id")
                if eid and eid not in id_map:
                    id_map[eid] = desc
    for elem in root.iter():
        eid = elem.attrib.get("id")
        if eid and eid not in id_map:
            id_map[eid] = elem
    return id_map


def _inline_use_in_parent(
    parent: ET.Element,
    *,
    root: ET.Element,
    id_map: dict[str, ET.Element],
    seen_ids: frozenset[str],
    depth: int,
    stats: dict[str, int],
) -> None:
    """parent 하위 모든 `<use>` 요소를 실제 `<g>` 도형 복제본으로 재귀 치환한다."""
    if depth > 8:
        return

    children = list(parent)
    for idx, child in enumerate(children):
        tag = _local_name(child.tag)
        if tag == "defs":
            continue

        if tag == "use":
            href = child.attrib.get("href") or child.attrib.get(f"{{{XLINK_NS}}}href")
            if not href or not href.startswith("#"):
                continue
            ref_id = href[1:]
            if not ref_id or ref_id in seen_ids:
                continue
            target = id_map.get(ref_id)
            if target is None:
                continue

            wrapper = ET.Element(_make_tag(root, "g"))
            for k, v in child.attrib.items():
                if k in _USE_SKIP_ATTRS:
                    continue
                wrapper.set(k, v)

            transforms: list[str] = []
            orig_tf = (child.attrib.get("transform") or "").strip()
            if orig_tf:
                transforms.append(orig_tf)
            x_val = child.attrib.get("x")
            y_val = child.attrib.get("y")
            if not _is_zero_length(x_val) or not _is_zero_length(y_val):
                tx = (x_val or "0").strip()
                ty = (y_val or "0").strip()
                transforms.append(f"translate({tx} {ty})")
            if transforms:
                wrapper.set("transform", " ".join(transforms))

            cloned = copy.deepcopy(target)
            _strip_ids(cloned)
            target_tag = _local_name(cloned.tag)

            if target_tag in ("g", "symbol"):
                if target_tag == "g" and not cloned.attrib:
                    for sub in list(cloned):
                        wrapper.append(sub)
                elif target_tag == "symbol":
                    for sub in list(cloned):
                        wrapper.append(sub)
                else:
                    wrapper.append(cloned)
            else:
                wrapper.append(cloned)

            # 복제된 요소 내부에 중첩된 `<use>`가 있으면 재귀 치환
            _inline_use_in_parent(
                wrapper,
                root=root,
                id_map=id_map,
                seen_ids=seen_ids | {ref_id},
                depth=depth + 1,
                stats=stats,
            )

            parent.remove(child)
            parent.insert(idx, wrapper)
            stats["inlined_uses"] += 1
        else:
            _inline_use_in_parent(
                child,
                root=root,
                id_map=id_map,
                seen_ids=seen_ids,
                depth=depth,
                stats=stats,
            )


def _replace_pattern_refs_in_parent(
    parent: ET.Element,
    pattern_map: dict[str, dict[str, Any]],
    stats: dict[str, int],
) -> None:
    """렌더링 트리 내 `url(#patternId)` 참조를 안전 단색 또는 투명(오버레이 제거)으로 치환한다."""
    to_remove: list[ET.Element] = []

    for child in list(parent):
        tag = _local_name(child.tag)
        if tag == "defs":
            continue

        drop_overlay_node = False

        for attr_name in ("fill", "stroke"):
            val = child.attrib.get(attr_name)
            if not val:
                continue
            m = _URL_REF_RE.search(val)
            if not m:
                continue
            pat_id = m.group(1)
            info = pattern_map.get(pat_id)
            if info is None:
                continue

            stats["replaced_patterns"] += 1
            if info["kind"] == "overlay_grain":
                child.set(attr_name, "none")
                if attr_name == "fill":
                    stroke_val = (child.attrib.get("stroke") or "").strip().lower()
                    if tag in _LEAF_SHAPE_TAGS and stroke_val in ("", "none"):
                        drop_overlay_node = True
            else:
                child.set(attr_name, info["color"])
                op = float(info.get("opacity", 1.0))
                if op < 0.999:
                    op_attr = "fill-opacity" if attr_name == "fill" else "stroke-opacity"
                    prev_op = _parse_opacity(child.attrib.get(op_attr), 1.0)
                    child.set(op_attr, f"{prev_op * op:.3g}")

        # inline style 속성 내부 url(#pat) 처리
        style_val = child.attrib.get("style")
        if style_val and "url(" in style_val:
            parts = []
            changed = False
            for raw_part in style_val.split(";"):
                if ":" not in raw_part:
                    if raw_part.strip():
                        parts.append(raw_part)
                    continue
                k, v = raw_part.split(":", 1)
                prop = k.strip().lower()
                m = _URL_REF_RE.search(v)
                if prop in ("fill", "stroke") and m and m.group(1) in pattern_map:
                    info = pattern_map[m.group(1)]
                    stats["replaced_patterns"] += 1
                    changed = True
                    if info["kind"] == "overlay_grain":
                        parts.append(f"{k.strip()}:none")
                    else:
                        parts.append(f"{k.strip()}:{info['color']}")
                else:
                    parts.append(raw_part)
            if changed:
                child.set("style", ";".join(parts))

        if drop_overlay_node:
            to_remove.append(child)
        else:
            _replace_pattern_refs_in_parent(child, pattern_map, stats)

    for node in to_remove:
        parent.remove(node)


def _parse_viewbox(root: ET.Element) -> tuple[float, float, float, float] | None:
    vb = (root.attrib.get("viewBox") or "").strip()
    if not vb:
        return None
    parts = re.split(r"[\s,]+", vb)
    if len(parts) != 4:
        return None
    try:
        return (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
    except ValueError:
        return None


def _is_full_canvas_bg_rect(elem: ET.Element, viewbox: tuple[float, float, float, float] | None) -> bool:
    if _local_name(elem.tag) != "rect":
        return False
    w_attr = (elem.attrib.get("width") or "").strip()
    h_attr = (elem.attrib.get("height") or "").strip()
    if w_attr == "100%" and h_attr == "100%":
        return True
    if viewbox is None:
        return False
    try:
        w = float(w_attr.removesuffix("px"))
        h = float(h_attr.removesuffix("px"))
    except ValueError:
        return False
    return w >= viewbox[2] * 0.95 and h >= viewbox[3] * 0.95


def _collect_referenced_ids(root: ET.Element) -> set[str]:
    """렌더링 트리 및 `<defs>` 간 전이 참조를 포함해 여전히 사용 중인 모든 ID를 수집한다."""
    direct_refs: set[str] = set()
    defs_by_id: dict[str, ET.Element] = {}

    def _scan_attrs(elem: ET.Element, target: set[str]) -> None:
        for k, v in elem.attrib.items():
            if k in ("href", f"{{{XLINK_NS}}}href") and v.startswith("#"):
                target.add(v[1:])
            if "url(" in v:
                for m in _URL_REF_RE.finditer(v):
                    target.add(m.group(1))

    for child in root:
        if _local_name(child.tag) == "defs":
            for def_item in child:
                eid = def_item.attrib.get("id")
                if eid:
                    defs_by_id[eid] = def_item
            continue
        for node in child.iter():
            _scan_attrs(node, direct_refs)

    # `<defs>` 내부에서 다른 `<defs>` 항목을 참조하는 경우(예: linearGradient href) 전이 추적
    resolved = set(direct_refs)
    queue = list(direct_refs)
    while queue:
        cid = queue.pop()
        def_elem = defs_by_id.get(cid)
        if def_elem is None:
            continue
        sub_refs: set[str] = set()
        for node in def_elem.iter():
            _scan_attrs(node, sub_refs)
        for sid in sub_refs:
            if sid not in resolved:
                resolved.add(sid)
                queue.append(sid)

    return resolved


def sanitize_svg_for_ppt(
    svg_text: str,
    *,
    inline_use: bool = True,
    flatten_patterns: bool = True,
    remove_background: bool = False,
) -> tuple[str, dict[str, Any]]:
    """SVG 문자열을 PowerPoint(PPT) 호환 형식으로 정리한다.

    Args:
        svg_text: 원본(또는 사용자 편집/스타일이 반영된) SVG 문자열.
        inline_use: True면 모든 `<use href="#...">`를 실제 `<g>` 도형으로 인라인 전개.
        flatten_patterns: True면 `<pattern>` 참조를 안전 단색/투명으로 평탄화하고 정의 삭제.
        remove_background: True면 `<g id="background">` 또는 캔버스 전체 배경 `<rect>` 제거.

    Returns:
        `(정리된 SVG 문자열, 통계 dict)` 튜플.
    """
    root = ET.fromstring(svg_text)
    if _local_name(root.tag) != "svg":
        raise ValueError("루트 요소가 <svg>가 아닙니다.")

    stats: dict[str, int] = {
        "inlined_uses": 0,
        "replaced_patterns": 0,
        "removed_pattern_defs": 0,
        "removed_background": 0,
        "pruned_defs": 0,
    }

    # 1. `<use>` 인라인화
    if inline_use:
        id_map = _build_id_map(root)
        _inline_use_in_parent(
            root,
            root=root,
            id_map=id_map,
            seen_ids=frozenset(),
            depth=0,
            stats=stats,
        )

    # 2. `<pattern>` 평탄화 및 제거
    if flatten_patterns:
        pattern_map: dict[str, dict[str, Any]] = {}
        for defs in list(root):
            if _local_name(defs.tag) != "defs":
                continue
            for item in list(defs):
                if _local_name(item.tag) == "pattern":
                    pid = item.attrib.get("id")
                    if pid:
                        pattern_map[pid] = _analyze_pattern(item)
                    defs.remove(item)
                    stats["removed_pattern_defs"] += 1

        if pattern_map:
            _replace_pattern_refs_in_parent(root, pattern_map, stats)

    # 3. 배경 레이어 제거
    if remove_background:
        removed_by_id = False
        for child in list(root):
            if _local_name(child.tag) in _SHARED_TAGS:
                continue
            cid = (child.attrib.get("id") or "").strip().lower()
            if cid in _BG_IDS:
                root.remove(child)
                stats["removed_background"] += 1
                removed_by_id = True

        if not removed_by_id:
            vb = _parse_viewbox(root)
            for child in list(root):
                if _local_name(child.tag) in _SHARED_TAGS:
                    continue
                if _is_full_canvas_bg_rect(child, vb):
                    root.remove(child)
                    stats["removed_background"] += 1
                break

    # 4. 인라인화 후 더 이상 참조되지 않는 `<defs>` 내 심볼/도형 정리
    if inline_use or flatten_patterns:
        still_used = _collect_referenced_ids(root)
        for defs in list(root):
            if _local_name(defs.tag) != "defs":
                continue
            for item in list(defs):
                tag = _local_name(item.tag)
                eid = item.attrib.get("id")
                if tag in _PRUNABLE_DEF_TAGS and (not eid or eid not in still_used):
                    defs.remove(item)
                    stats["pruned_defs"] += 1
            if len(defs) == 0:
                root.remove(defs)

    try:
        ET.indent(root, space="  ")
    except Exception:
        pass
    out_svg = ET.tostring(root, encoding="unicode").strip() + "\n"
    return out_svg, stats
