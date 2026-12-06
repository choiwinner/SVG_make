"""FastAPI GUI 백엔드 및 레이어 분리 API 통합 테스트."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from fastapi.testclient import TestClient

from svg_make.gui.server import create_app

TEST_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
  <defs><g id="dot"><circle r="4"/></g></defs>
  <g id="frame"><rect x="10" y="10" width="492" height="492" fill="none" stroke="#000"/></g>
  <g id="labels"><use href="#dot" x="40" y="40"/><text x="60" y="45">TEST</text></g>
</svg>"""


def _setup_workspace(tmp_path: Path) -> Path:
    """테스트용 샘플·출력 결과 폴더를 구성한다."""
    (tmp_path / "samples").mkdir()
    (tmp_path / "samples" / "demo.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    out_dir = tmp_path / "outputs" / "demo_run"
    out_dir.mkdir(parents=True)
    (out_dir / "input.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (out_dir / "output.svg").write_text(TEST_SVG, encoding="utf-8")
    (out_dir / "raw.txt").write_text(TEST_SVG, encoding="utf-8")
    (out_dir / "run.json").write_text(
        json.dumps(
            {
                "input_image": "samples\\demo.png",
                "profile": "P6",
                "quant": "nf4",
                "resolution": 2048,
                "new_tokens": 120,
                "seconds": 10.5,
                "tokens_per_sec": 11.4,
                "peak_alloc_gb": 3.5,
                "peak_reserved_gb": 4.2,
                "status": "ok",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return tmp_path


def test_gui_static_and_status_endpoints(tmp_path: Path) -> None:
    """메인 HTML, 정적 에셋, 상태·예상 VRAM·샘플·히스토리 API가 정상 응답해야 한다."""
    ws = _setup_workspace(tmp_path)
    app = create_app(workspace_dir=ws)
    client = TestClient(app)

    res_home = client.get("/")
    assert res_home.status_code == 200
    assert "Unlimited-SVG Studio" in res_home.text
    assert "layerPanel" in res_home.text

    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    res_status = client.get("/api/status")
    assert res_status.status_code == 200
    assert "gpu" in res_status.json()

    res_est = client.post(
        "/api/estimate",
        json={"profile": "P6", "resolution": 2048, "max_new_tokens": 30000},
    )
    assert res_est.status_code == 200
    assert res_est.json()["profile"]["name"] == "P6"

    samples = client.get("/api/samples").json()
    assert len(samples) == 1 and samples[0]["name"] == "demo.png"

    history = client.get("/api/history").json()
    assert len(history) == 1
    assert history[0]["id"] == "demo_run"
    assert history[0]["has_svg"] is True


def test_gui_layer_endpoints(tmp_path: Path) -> None:
    """레이어 목록 조회, 선택 조합 SVG, 일괄 ZIP, 로컬 분리 저장 API가 모두 정상 동작해야 한다."""
    ws = _setup_workspace(tmp_path)
    app = create_app(workspace_dir=ws)
    client = TestClient(app)

    res_layers = client.get("/api/layers", params={"item_id": "demo_run"})
    assert res_layers.status_code == 200
    body = res_layers.json()
    assert body["count"] == 2
    assert [ly["id"] for ly in body["layers"]] == ["frame", "labels"]

    # 단일 레이어 SVG 내보내기
    res_svg = client.post(
        "/api/layers/export-svg",
        json={"item_id": "demo_run", "layer_ids": ["frame"], "filename_prefix": "demo"},
    )
    assert res_svg.status_code == 200
    assert "image/svg+xml" in res_svg.headers["content-type"]
    assert 'id="frame"' in res_svg.text
    assert 'id="labels"' not in res_svg.text
    assert 'id="dot"' in res_svg.text
    ET.fromstring(res_svg.text)

    # 개별 레이어 ZIP 내보내기
    res_zip = client.post(
        "/api/layers/export-zip",
        json={"item_id": "demo_run", "layer_ids": ["frame", "labels"]},
    )
    assert res_zip.status_code == 200
    assert res_zip.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(res_zip.content), "r") as zf:
        names = set(zf.namelist())
        assert "01_frame.svg" in names
        assert "02_labels.svg" in names
        assert "layers.json" in names

    # 로컬 outputs/.../layers/ 저장
    res_local = client.post(
        "/api/layers/save-local",
        json={"item_id": "demo_run", "layer_ids": ["frame", "labels"]},
    )
    assert res_local.status_code == 200
    assert res_local.json()["count"] == 2
    assert (ws / "outputs" / "demo_run" / "layers" / "01_frame.svg").is_file()
    assert (ws / "outputs" / "demo_run" / "layers" / "02_labels.svg").is_file()


def test_path_traversal_blocked(tmp_path: Path) -> None:
    """출력 루트 바깥의 경로 접근 시도는 차단되어야 한다."""
    ws = _setup_workspace(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")
    app = create_app(workspace_dir=ws)
    client = TestClient(app)

    res = client.get("/api/layers", params={"item_id": "../secret.txt"})
    assert res.status_code in (403, 404)


def test_engine_initial_status_allows_svg_extraction() -> None:
    """engine.py의 초기 status가 후처리 조건을 건너뛰지 않는지 회귀 검증한다."""
    import inspect
    from svg_make import engine

    src = inspect.getsource(engine.SvgEngine.convert)
    assert 'status = "running"' in src
    assert 'elif status not in ("oom", "error"):' in src


def test_gui_vtracer_convert_endpoint(tmp_path: Path) -> None:
    """POST /api/convert?engine=vtracer가 GPU/모델 없이도 SVG·레이어·히스토리를 생성해야 한다."""
    import time
    from PIL import Image, ImageDraw

    ws = _setup_workspace(tmp_path)
    img = Image.new("RGB", (200, 160), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 30, 160, 130], outline=(0, 0, 0), width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    app = create_app(workspace_dir=ws)
    client = TestClient(app)

    res = client.post(
        "/api/convert",
        files={"file": ("bracket.png", buf.getvalue(), "image/png")},
        data={
            "engine": "vtracer",
            "trace_preset": "cad_bw",
            "auto_crop": "true",
            "enhance_lines": "true",
            "group_by_color": "true",
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["engine"] == "vtracer"
    out_id = payload["out_id"]

    # 백그라운드 스레드 완료 대기 (최대 5초)
    for _ in range(50):
        st = client.get("/api/status").json()
        if st["active_job"] is None:
            break
        time.sleep(0.1)

    history = client.get("/api/history").json()
    match = next((h for h in history if h["id"] == out_id), None)
    assert match is not None
    assert match["name"] == "bracket.png"
    assert match["status"] == "ok"
    assert match["has_svg"] is True
    assert match["meta"]["engine"] == "vtracer"

    res_layers = client.get("/api/layers", params={"item_id": out_id})
    assert res_layers.status_code == 200
    assert res_layers.json()["count"] >= 1


def test_gui_ppt_svg_export_and_roi_convert(tmp_path: Path) -> None:
    """POST /api/export/ppt-svg 및 ROI가 포함된 ppt_photo 변환이 정상 동작해야 한다."""
    import time
    from PIL import Image, ImageDraw

    ws = _setup_workspace(tmp_path)
    app = create_app(workspace_dir=ws)
    client = TestClient(app)

    # /api/status에 신규 PPT 프리셋이 노출되어야 한다.
    status_body = client.get("/api/status").json()
    assert "ppt_illustration" in status_body["trace_presets"]
    assert "ppt_photo" in status_body["trace_presets"]
    assert "ppt_lineart" in status_body["trace_presets"]

    # 1. item_id 기반 PPT 호환 SVG 정리(<use> 인라인 전개 검증)
    res_ppt = client.post(
        "/api/export/ppt-svg",
        json={"item_id": "demo_run", "inline_use": True, "flatten_patterns": True},
    )
    assert res_ppt.status_code == 200
    assert "image/svg+xml" in res_ppt.headers["content-type"]
    stats = json.loads(res_ppt.headers["x-ppt-sanitize-stats"])
    assert stats["inlined_uses"] == 1
    root = ET.fromstring(res_ppt.text)
    assert all(not el.tag.endswith("use") for el in root.iter())

    # 2. ROI 파라미터 + ppt_photo 프리셋 변환 테스트
    img = Image.new("RGB", (240, 240), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 190, 190], fill=(70, 80, 90), outline=(20, 20, 20), width=4)
    draw.rectangle([90, 90, 150, 150], fill=(220, 185, 60))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    res_conv = client.post(
        "/api/convert",
        files={"file": ("socket_roi.png", buf.getvalue(), "image/png")},
        data={
            "engine": "vtracer",
            "trace_preset": "ppt_photo",
            "auto_crop": "false",
            "roi": "[0.15, 0.15, 0.7, 0.7]",
        },
    )
    assert res_conv.status_code == 200
    out_id = res_conv.json()["out_id"]

    for _ in range(50):
        st = client.get("/api/status").json()
        if st["active_job"] is None:
            break
        time.sleep(0.1)

    history = client.get("/api/history").json()
    match = next((h for h in history if h["id"] == out_id), None)
    assert match is not None
    assert match["status"] == "ok"
    assert match["meta"]["trace_preset"] == "ppt_photo"
    assert match["meta"]["preprocess"]["roi_applied"] is True
