"""생성된 원시 텍스트에서 SVG 추출, XML 검증 및 비교용 HTML 생성 모듈."""

from __future__ import annotations

import html
import re
from pathlib import Path
from xml.etree import ElementTree

_SVG_PATTERN = re.compile(r"<svg\b.*?</svg>", re.DOTALL)


def extract_and_validate_svg(raw_text: str) -> tuple[str | None, str, str | None]:
    """생성된 텍스트에서 `<svg>...</svg>`를 추출하고 XML 구문을 검증한다.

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
    except ElementTree.ParseError as exc:
        return None, "invalid_xml", f"SVG XML 구문 검증 실패: {exc}"

    return svg, "ok", None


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
