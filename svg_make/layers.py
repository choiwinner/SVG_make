"""SVG 최상위 레이어(`<g id="...">` 등) 분석, 선택 조합 및 개별 분리 내보내기 모듈."""

from __future__ import annotations

import copy
import io
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

# 직렬화 시 ns0: 접두사가 붙지 않도록 SVG 기본 네임스페이스 등록
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

# 모든 개별 레이어 SVG에 공통으로 포함되어야 하는 공유 리소스 태그
_SHARED_TAGS = {"defs", "style", "metadata", "title", "desc"}
_SHAPE_TAGS = {
    "path",
    "rect",
    "circle",
    "ellipse",
    "line",
    "polyline",
    "polygon",
    "use",
    "image",
}


def _local_name(tag: str) -> str:
    """XML 네임스페이스 URI를 제거한 로컬 태그명을 반환한다."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _safe_filename(name: str) -> str:
    """레이어 ID를 파일명에 안전한 문자열로 정제한다."""
    cleaned = re.sub(r"[^0-9A-Za-z가-힣_\-]+", "_", name).strip("_")
    return cleaned[:64] or "layer"


@dataclass(frozen=True)
class SvgLayer:
    """SVG 내 단일 최상위 레이어 정보."""

    index: int
    id: str
    tag: str
    shape_count: int
    text_count: int
    has_use: bool
    svg_text: str

    def to_dict(self, *, include_svg: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "index": self.index,
            "id": self.id,
            "tag": self.tag,
            "shape_count": self.shape_count,
            "text_count": self.text_count,
            "has_use": self.has_use,
        }
        if include_svg:
            data["svg_text"] = self.svg_text
        return data


def _serialize_svg(root: ET.Element) -> str:
    """ElementTree SVG 루트를 깔끔한 UTF-8 문자열로 직렬화한다."""
    try:
        ET.indent(root, space="  ")
    except Exception:
        pass
    text = ET.tostring(root, encoding="unicode")
    return text.strip() + "\n"


def _build_svg_shell(orig_root: ET.Element, shared_nodes: list[ET.Element]) -> ET.Element:
    """원본 `<svg>` 속성(viewBox, width, height 등)과 공유 `<defs>`/`<style>`을 복제한 껍데기를 만든다."""
    shell = ET.Element(orig_root.tag, dict(orig_root.attrib))
    for node in shared_nodes:
        shell.append(copy.deepcopy(node))
    return shell


def _inspect_svg(svg_text: str) -> tuple[ET.Element, list[ET.Element], list[tuple[str, ET.Element]]]:
    """SVG 문자열을 파싱하여 (루트, 공유 리소스 목록, (레이어 ID, 요소) 목록)을 반환한다."""
    root = ET.fromstring(svg_text)
    if _local_name(root.tag) != "svg":
        raise ValueError("루트 요소가 <svg>가 아닙니다.")

    shared: list[ET.Element] = []
    layers: list[tuple[str, ET.Element]] = []
    used_ids: set[str] = set()

    for child in list(root):
        tag = _local_name(child.tag)
        if tag in _SHARED_TAGS:
            shared.append(child)
            continue

        raw_id = (child.attrib.get("id") or "").strip()
        if not raw_id:
            raw_id = f"layer-{len(layers) + 1}"
        # 중복 ID 충돌 방지
        layer_id = raw_id
        suffix = 2
        while layer_id in used_ids:
            layer_id = f"{raw_id}-{suffix}"
            suffix += 1
        used_ids.add(layer_id)
        layers.append((layer_id, child))

    return root, shared, layers


def parse_svg_layers(svg_text: str) -> list[SvgLayer]:
    """SVG 문자열에서 최상위 레이어 목록과 각 레이어의 단독 SVG 문서를 추출한다."""
    root, shared, raw_layers = _inspect_svg(svg_text)
    results: list[SvgLayer] = []

    for idx, (layer_id, node) in enumerate(raw_layers):
        shape_count = 0
        text_count = 0
        has_use = False
        for desc in node.iter():
            t = _local_name(desc.tag)
            if t in _SHAPE_TAGS:
                shape_count += 1
            if t == "text":
                text_count += 1
            if t == "use":
                has_use = True

        single_root = _build_svg_shell(root, shared)
        single_root.append(copy.deepcopy(node))

        results.append(
            SvgLayer(
                index=idx,
                id=layer_id,
                tag=_local_name(node.tag),
                shape_count=shape_count,
                text_count=text_count,
                has_use=has_use,
                svg_text=_serialize_svg(single_root),
            )
        )

    return results


def build_filtered_svg(svg_text: str, included_ids: list[str]) -> str:
    """지정된 레이어 ID 목록만 포함한 조합 SVG 문서를 생성한다.

    원본의 `viewBox`, `width`, `height`, `<defs>`/`<style>`은 그대로 유지한다.
    """
    root, shared, raw_layers = _inspect_svg(svg_text)
    wanted = set(included_ids)
    out_root = _build_svg_shell(root, shared)
    for layer_id, node in raw_layers:
        if layer_id in wanted:
            out_root.append(copy.deepcopy(node))
    return _serialize_svg(out_root)


def save_split_layers(
    svg_text: str,
    layers_dir: str | Path,
    *,
    included_ids: list[str] | None = None,
) -> list[Path]:
    """각 레이어를 지정 디렉터리에 `01_<레이어ID>.svg` 형태로 개별 저장하고 경로 목록을 반환한다."""
    target_dir = Path(layers_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    layers = parse_svg_layers(svg_text)
    wanted = set(included_ids) if included_ids is not None else None
    saved: list[Path] = []
    manifest: list[dict[str, Any]] = []

    for layer in layers:
        if wanted is not None and layer.id not in wanted:
            continue
        filename = f"{layer.index + 1:02d}_{_safe_filename(layer.id)}.svg"
        file_path = target_dir / filename
        file_path.write_text(layer.svg_text, encoding="utf-8")
        saved.append(file_path)
        manifest.append({**layer.to_dict(include_svg=False), "file": filename})

    (target_dir / "layers.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return saved


def export_layers_zip(
    svg_text: str,
    *,
    stem: str = "output",
    included_ids: list[str] | None = None,
) -> bytes:
    """개별 레이어 SVG 파일들과 선택 조합 SVG, layers.json을 하나의 ZIP 바이트로 묶는다."""
    layers = parse_svg_layers(svg_text)
    selected = (
        [ly for ly in layers if ly.id in set(included_ids)]
        if included_ids is not None
        else layers
    )
    selected_ids = [ly.id for ly in selected]
    combined_svg = build_filtered_svg(svg_text, selected_ids)

    buf = io.BytesIO()
    manifest: list[dict[str, Any]] = []
    safe_stem = _safe_filename(stem)

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"00_{safe_stem}_combined.svg", combined_svg.encode("utf-8"))
        for layer in selected:
            filename = f"{layer.index + 1:02d}_{_safe_filename(layer.id)}.svg"
            zf.writestr(filename, layer.svg_text.encode("utf-8"))
            manifest.append({**layer.to_dict(include_svg=False), "file": filename})
        zf.writestr(
            "layers.json",
            json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
        )

    return buf.getvalue()
