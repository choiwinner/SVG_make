"""PowerPoint(PPT) 호환 SVG 정리(sanitize_svg_for_ppt) 단위 테스트."""

from __future__ import annotations

from xml.etree import ElementTree as ET

from svg_make.ppt_export import sanitize_svg_for_ppt

SAMPLE_AI_SVG = """<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1024" height="1024" viewBox="0 0 1024 1024">
  <defs>
    <linearGradient id="metal" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#a4a6a3"/>
      <stop offset="1" stop-color="#777b78"/>
    </linearGradient>
    <linearGradient id="hole" x1="0" y1="0" x2="0" y2="1">
      <stop stop-color="#171b19"/>
      <stop offset="1" stop-color="#777b75"/>
    </linearGradient>
    <pattern id="metalGrain" width="12" height="12" patternUnits="userSpaceOnUse">
      <path d="M0 0H12M0 5H12" stroke="#e0e1d8" opacity="0.2" stroke-width="1"/>
    </pattern>
    <pattern id="solidTile" width="10" height="10" patternUnits="userSpaceOnUse">
      <rect width="10" height="10" fill="#d97706"/>
    </pattern>
    <g id="screw">
      <ellipse rx="14" ry="11" fill="#b0b2a8" cx="11"/>
      <ellipse cy="-2" rx="9" ry="7" fill="url(#hole)" cx="11"/>
    </g>
    <g id="pair">
      <use href="#screw" x="0" y="0"/>
      <use xlink:href="#screw" x="30" y="10"/>
    </g>
  </defs>
  <g id="background">
    <rect x="0" y="0" width="1024" height="1024" fill="#ffffff"/>
  </g>
  <g id="body">
    <path d="M100 100H600V500H100Z" fill="url(#metal)"/>
    <path d="M100 100H600V500H100Z" fill="url(#metalGrain)"/>
    <rect x="200" y="200" width="80" height="80" fill="url(#solidTile)"/>
    <use href="#pair" transform="translate(50 60) rotate(15)"/>
    <text x="300" y="300" fill="#111">HBM</text>
  </g>
</svg>"""


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[1] if "}" in tag else tag


def test_sanitize_inlines_nested_uses_and_flattens_patterns() -> None:
    """중첩 `<use>`가 모두 인라인화되고 `<pattern>`이 안전 변환·제거되어야 한다."""
    clean_svg, stats = sanitize_svg_for_ppt(
        SAMPLE_AI_SVG,
        inline_use=True,
        flatten_patterns=True,
        remove_background=True,
    )
    root = ET.fromstring(clean_svg)

    tags = [_local(el.tag) for el in root.iter()]
    assert "use" not in tags
    assert "pattern" not in tags

    # <use> 1(pair) + 내부 중첩 2(screw) = 총 3회 인라인 전개
    assert stats["inlined_uses"] == 3
    assert stats["removed_pattern_defs"] == 2
    assert stats["replaced_patterns"] == 2
    assert stats["removed_background"] == 1

    # background 레이어는 제거되어야 한다
    top_ids = {el.attrib.get("id") for el in root}
    assert "background" not in top_ids
    assert "body" in top_ids

    # 참조가 남은 그라디언트(metal, hole)는 <defs>에 보존, 미참조 심볼(screw, pair)은 정리
    defs = next(el for el in root if _local(el.tag) == "defs")
    def_ids = {el.attrib.get("id") for el in defs}
    assert "metal" in def_ids
    assert "hole" in def_ids
    assert "screw" not in def_ids
    assert "pair" not in def_ids

    # solidTile 패턴 사각형은 단색 #d97706으로 대체되고,
    # 투명 오버레이(metalGrain) 전용 패스는 하부 그라디언트를 가리지 않도록 제거되어야 한다.
    body = next(el for el in root if el.attrib.get("id") == "body")
    rects = [el for el in body.iter() if _local(el.tag) == "rect"]
    assert any(r.attrib.get("fill") == "#d97706" for r in rects)
    assert "url(#metalGrain)" not in clean_svg
    assert "url(#solidTile)" not in clean_svg

    # 인라인 전개된 screw 내부 ellipse가 4개(2개 나사 × 2개 타원) 존재해야 한다.
    ellipses = [el for el in body.iter() if _local(el.tag) == "ellipse"]
    assert len(ellipses) == 4


def test_sanitize_removes_full_canvas_rect_when_no_bg_group() -> None:
    """`<g id="background">`가 없는 단순 SVG에서도 전체 캔버스 배경 `<rect>`가 제거되어야 한다."""
    flat_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 300">'
        '<rect width="100%" height="100%" fill="#fff"/>'
        '<circle cx="200" cy="150" r="60" fill="#2563eb"/>'
        "</svg>"
    )
    clean_svg, stats = sanitize_svg_for_ppt(flat_svg, remove_background=True)
    root = ET.fromstring(clean_svg)
    tags = [_local(el.tag) for el in root]
    assert "rect" not in tags
    assert "circle" in tags
    assert stats["removed_background"] == 1
