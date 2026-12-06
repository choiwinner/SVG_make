@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_HUB_DISABLE_TELEMETRY=1

if not exist ".venv\Scripts\python.exe" (
    echo [오류] 가상환경^(.venv^)이 없습니다. 먼저 'uv sync --python 3.12'를 실행해 주세요.
    pause
    exit /b 1
)

echo ==================================================
echo   Unlimited-SVG Studio GUI 서버를 시작합니다...
echo   브라우저가 자동으로 열리지 않으면 아래 주소로 접속하세요:
echo   http://127.0.0.1:7860
echo ==================================================
echo.

".venv\Scripts\python.exe" -m svg_make.gui.server --host 127.0.0.1 --port 7860
if errorlevel 1 (
    echo.
    echo [오류] GUI 서버 실행 중 문제가 발생했습니다.
    pause
)
endlocal
