"""SVG 추출·XML 검증 및 비교 HTML 생성 단위 테스트."""

from __future__ import annotations

from pathlib import Path

from svg_make.postprocess import extract_and_validate_svg, write_compare_html


def test_extract_valid_svg_with_surrounding_text() -> None:
    """앞뒤 불필요한 텍스트가 있어도 정상적인 SVG를 추출하고 검증해야 한다."""
    raw = (
        '설명 텍스트\n'
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">'
        '<rect x="10" y="10" width="80" height="80" fill="#ff0000" />'
        "</svg>\n<｜end▁of▁sentence｜>"
    )
    svg, status, err = extract_and_validate_svg(raw)
    assert status == "ok"
    assert err is None
    assert svg is not None
    assert svg.startswith("<svg ")
    assert svg.endswith("</svg>")


def test_extract_incomplete_svg() -> None:
    """닫는 </svg> 태그가 없으면 incomplete 상태여야 한다."""
    raw = '<svg xmlns="http://www.w3.org/2000/svg" width="100"><circle cx="50" cy="50" r="40" />'
    svg, status, err = extract_and_validate_svg(raw)
    assert svg is None
    assert status == "incomplete"
    assert err is not None


def test_extract_garbage_text() -> None:
    """SVG 태그가 전혀 없는 문자열은 incomplete 상태여야 한다."""
    raw = "이것은 SVG가 아닌 일반 텍스트 출력입니다."
    svg, status, err = extract_and_validate_svg(raw)
    assert svg is None
    assert status == "incomplete"
    assert err is not None


def test_extract_malformed_xml_svg() -> None:
    """닫는 태그는 있으나 XML 구문이 깨진 경우 invalid_xml 상태여야 한다."""
    raw = '<svg xmlns="http://www.w3.org/2000/svg"><rect x="0" y="0"></svg>'
    svg, status, err = extract_and_validate_svg(raw)
    assert svg is None
    assert status == "invalid_xml"
    assert err is not None


def test_write_compare_html(tmp_path: Path) -> None:
    """비교용 정적 HTML 파일이 정상 생성되고 이미지 경로를 포함해야 한다."""
    html_path = write_compare_html(tmp_path, title="차트 비교")
    assert html_path.exists()
    content = html_path.read_text(encoding="utf-8")
    assert "input.png" in content
    assert "output.svg" in content
    assert "차트 비교" in content
