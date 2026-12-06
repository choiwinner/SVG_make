"""생성된 원시 텍스트에서 SVG 추출, XML 검증 및 비교용 HTML 생성 모듈."""

from __future__ import annotations

import html
import re
from pathlib import Path
from xml.etree import ElementTree

_SVG_PATTERN = re.compile(r"<svg\b.*?</svg>", re.DOTALL)
_INVALID_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_BARE_AMP_RE = re.compile(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)")
_UNCLOSED_ATTR_BEFORE_CLOSE_RE = re.compile(
    r'<([A-Za-z_][\w:.-]*)(\b[^<>]*?\s+([A-Za-z_:][\w:.-]*)\s*=\s*"([^"<>]*))</\1>'
)
_START_TAG_RE = re.compile(r"<([A-Za-z_][\w:.-]*)(\s[^>]*?)?(/?)>", re.DOTALL)
_ATTR_RE = re.compile(
    r'([A-Za-z_:][\w:.-]*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')', re.DOTALL
)


def _deduplicate_tag_attrs(svg: str) -> str:
    """단일 XML 시작 태그 내 중복 속성(예: fill 두 번 선언)이 있으면 마지막 값만 유지한다."""

    def _fix_tag(match: re.Match[str]) -> str:
        tag = match.group(1)
        attr_str = match.group(2) or ""
        self_close = match.group(3) or ""
        if not attr_str.strip():
            return match.group(0)
        attrs = list(_ATTR_RE.finditer(attr_str))
        if len(attrs) < 2:
            return match.group(0)
        seen: dict[str, int] = {}
        for idx, am in enumerate(attrs):
            seen[am.group(1)] = idx
        if len(seen) == len(attrs):
            return match.group(0)
        rebuilt: list[str] = []
        for idx, am in enumerate(attrs):
            if seen[am.group(1)] == idx:
                rebuilt.append(am.group(0))
        return f"<{tag} {' '.join(rebuilt)}{self_close}>"

    return _START_TAG_RE.sub(_fix_tag, svg)


def repair_svg_xml(svg: str) -> str:
    """AI 생성 SVG에서 자주 발생하는 경미한 XML 구문 오류를 보수적으로 자동 보정한다.

    구조적 태그 불일치(예: 닫히지 않은 `<rect>` 등)는 임의로 고치지 않으며,
    아래 4가지 명확한 구문 오타만 안전하게 교정한다:
      1. XML 1.0 비허용 제어 문자 제거
      2. 이스케이프되지 않은 단독 `&` -> `&amp;`
      3. 닫는 태그 직전의 미종료 속성 따옴표 (예: `<text ... data-ocr="HOT</text>`)
      4. 단일 시작 태그 내 중복 속성 정리
    """
    fixed = _INVALID_XML_CTRL_RE.sub("", svg)
    fixed = _BARE_AMP_RE.sub("&amp;", fixed)

    def _fix_unclosed_attr(m: re.Match[str]) -> str:
        tag = m.group(1)
        head = m.group(2)
        val = m.group(4)
        inner = val if tag.lower() in ("text", "tspan") else ""
        return f'<{tag}{head}">{inner}</{tag}>'

    fixed = _UNCLOSED_ATTR_BEFORE_CLOSE_RE.sub(_fix_unclosed_attr, fixed)
    fixed = _deduplicate_tag_attrs(fixed)
    return fixed


def extract_and_validate_svg(raw_text: str) -> tuple[str | None, str, str | None]:
    """생성된 텍스트에서 `<svg>...</svg>`를 추출하고 XML 구문을 검증한다.

    엄격 파싱이 실패하면 경미한 구문 오류에 한해 자동 보정을 1회 시도하고,
    보정 결과가 엄격 XML 파싱을 통과할 때만 정상(`ok`)으로 채택한다.

    Returns:
        (svg_text, status, error_message)
        - status == "ok": 완전한 SVG가 추출되고 XML 파싱을 통과함.
        - status == "incomplete": 완전한 `<svg>...</svg>` 블록이 없음.
        - status == "invalid_xml": 블록은 있으나 XML 파싱 오류가 발생함.
    """
    match = _SVG_PATTERN.search(raw_text)
    if match is None:
        return None, "incomplete", "완전한 <svg>...</svg> 블록을 찾지 못했습니다."

    svg = match.group()
    try:
        ElementTree.fromstring(svg)
        return svg, "ok", None
    except ElementTree.ParseError as orig_exc:
        repaired = repair_svg_xml(svg)
        if repaired != svg:
            try:
                ElementTree.fromstring(repaired)
                return repaired, "ok", None
            except ElementTree.ParseError:
                pass
        return None, "invalid_xml", f"SVG XML 구문 검증 실패: {orig_exc}"


def write_compare_html(
    out_dir: str | Path,
    *,
    title: str = "Unlimited-SVG 비교",
    input_filename: str = "input.png",
    svg_filename: str = "output.svg",
) -> Path:
    """전처리된 입력 이미지와 생성된 SVG를 나란히 비교하는 정적 HTML을 만든다."""
    target_dir = Path(out_dir)
    html_path = target_dir / "compare.html"
    safe_title = html.escape(title)
    safe_input = html.escape(input_filename)
    safe_svg = html.escape(svg_filename)

    content = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{safe_title}</title>
  <style>
    body {{
      font-family: "Malgun Gothic", sans-serif;
      margin: 24px;
      background: #f5f5f7;
      color: #1d1d1f;
    }}
    h1 {{ font-size: 20px; margin-bottom: 16px; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 20px;
    }}
    .card {{
      background: #ffffff;
      border-radius: 10px;
      padding: 16px;
      box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
    }}
    .card h2 {{ font-size: 15px; margin: 0 0 12px; color: #444; }}
    .frame {{
      display: flex;
      justify-content: center;
      align-items: center;
      background: repeating-conic-gradient(#eee 0% 25%, #fff 0% 50%) 50% / 16px 16px;
      border: 1px solid #ddd;
      border-radius: 6px;
      padding: 8px;
    }}
    img {{
      max-width: 100%;
      height: auto;
      display: block;
    }}
  </style>
</head>
<body>
  <h1>{safe_title}</h1>
  <div class="grid">
    <div class="card">
      <h2>입력 이미지 ({safe_input})</h2>
      <div class="frame"><img src="{safe_input}" alt="입력 이미지" /></div>
    </div>
    <div class="card">
      <h2>생성된 SVG ({safe_svg})</h2>
      <div class="frame"><img src="{safe_svg}" alt="생성된 SVG" /></div>
    </div>
  </div>
</body>
</html>
"""
    html_path.write_text(content, encoding="utf-8")
    return html_path
