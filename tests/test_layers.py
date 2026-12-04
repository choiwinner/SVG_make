"""SVG 레이어 분석, 필터링 조합, 로컬 분리 저장 및 ZIP 내보내기 단위 테스트."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from svg_make.layers import (
    build_filtered_svg,
    export_layers_zip,
    parse_svg_layers,
    save_split_layers,
)

SAMPLE_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
  <defs>
    <pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse">
      <path d="M0 0V8" stroke="#000"/>
    </pattern>
    <g id="arrow"><path d="M0 0L10 3L10 -3Z"/></g>
  </defs>
  <g id="front-view">
    <rect x="100" y="100" width="200" height="150" fill="none" stroke="#000"/>
    <circle cx="200" cy="175" r="30"/>
  </g>
  <g id="section-view">
    <rect x="100" y="400" width="200" height="40" fill="url(#hatch)"/>
  </g>
  <g id="dimensions">
    <use href="#arrow" x="100" y="80"/>
    <text x="200" y="75">120.0</text>
    <text x="50" y="175">80.0</text>
  </g>
  <g>
    <path d="M0 0H10"/>
  </g>
</svg>"""


def test_parse_svg_layers_preserves_defs_and_counts() -> None:
    """각 레이어가 정확히 추출되고 공유 <defs>가 모든 단독 SVG에 포함되어야 한다."""
    layers = parse_svg_layers(SAMPLE_SVG)
    assert [ly.id for ly in layers] == [
        "front-view",
        "section-view",
        "dimensions",
        "layer-4",
    ]

    assert layers[0].shape_count == 2
    assert layers[0].text_count == 0
    assert layers[2].shape_count == 1
    assert layers[2].text_count == 2
    assert layers[2].has_use is True

    # 모든 단독 SVG가 유효한 XML이고 ns0: 접두사 없이 <defs>를 유지해야 함
    for ly in layers:
        assert "ns0:" not in ly.svg_text
        assert 'id="hatch"' in ly.svg_text
        assert 'id="arrow"' in ly.svg_text
        root = ET.fromstring(ly.svg_text)
        assert root.attrib["viewBox"] == "0 0 1024 1024"


def test_build_filtered_svg_subset() -> None:
    """선택된 레이어 ID만 결과 SVG에 포함되어야 한다."""
    filtered = build_filtered_svg(SAMPLE_SVG, ["front-view", "dimensions"])
    assert 'id="front-view"' in filtered
    assert 'id="dimensions"' in filtered
    assert 'id="section-view"' not in filtered
    assert 'id="hatch"' in filtered
    ET.fromstring(filtered)


def test_save_split_layers(tmp_path: Path) -> None:
    """개별 레이어 SVG 파일과 layers.json 매니페스트가 정상 생성되어야 한다."""
    saved = save_split_layers(SAMPLE_SVG, tmp_path / "layers")
    assert len(saved) == 4
    assert (tmp_path / "layers" / "01_front-view.svg").is_file()
    assert (tmp_path / "layers" / "03_dimensions.svg").is_file()

    manifest = json.loads((tmp_path / "layers" / "layers.json").read_text(encoding="utf-8"))
    assert len(manifest) == 4
    assert manifest[0]["id"] == "front-view"
    assert manifest[0]["file"] == "01_front-view.svg"


def test_export_layers_zip() -> None:
    """ZIP 아카이브에 조합본, 개별 레이어, 매니페스트가 모두 포함되어야 한다."""
    raw_zip = export_layers_zip(
        SAMPLE_SVG, stem="cad_test", included_ids=["front-view", "section-view"]
    )
    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
        names = set(zf.namelist())
        assert "00_cad_test_combined.svg" in names
        assert "01_front-view.svg" in names
        assert "02_section-view.svg" in names
        assert "layers.json" in names
        assert "03_dimensions.svg" not in names
        ET.fromstring(zf.read("00_cad_test_combined.svg").decode("utf-8"))
        ET.fromstring(zf.read("01_front-view.svg").decode("utf-8"))
