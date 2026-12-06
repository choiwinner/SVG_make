# baidu/Unlimited-SVG 모델 가중치 및 원격 코드 다운로드 스크립트
param(
    [string]$ModelId = "baidu/Unlimited-SVG",
    [string]$LocalDir = "models/Unlimited-SVG",
    [int]$MaxRetries = 10
)

$ErrorActionPreference = "Stop"
$env:HF_HUB_OFFLINE = "0"
$env:TRANSFORMERS_OFFLINE = "0"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:HF_HUB_DOWNLOAD_TIMEOUT = "120"
$env:PYTHONUTF8 = "1"

Write-Host "모델 다운로드 시작: $ModelId -> $LocalDir (약 6.7GB)"

$pyExe = Join-Path ".venv" "Scripts\python.exe"
if (-not (Test-Path $pyExe)) {
    throw "가상환경(.venv)을 찾을 수 없습니다. 먼저 'uv sync --python 3.12'를 실행하세요."
}

$code = @"
import sys
import time
from huggingface_hub import snapshot_download

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

max_retries = $MaxRetries
for attempt in range(1, max_retries + 1):
    try:
        print(f'[시도 {attempt}/{max_retries}] Hugging Face에서 다운로드 중...', flush=True)
        path = snapshot_download(
            repo_id='$ModelId',
            local_dir='$LocalDir',
            max_workers=2,
        )
        print(f'모델 다운로드가 완료되었습니다: {path}', flush=True)
        sys.exit(0)
    except Exception as exc:
        print(f'[경고] 시도 {attempt} 실패: {exc}', flush=True)
        if attempt == max_retries:
            sys.exit(1)
        time.sleep(3)
"@

& $pyExe -c $code
if ($LASTEXITCODE -ne 0) {
    throw "모델 다운로드에 실패했습니다 (종료 코드: $LASTEXITCODE)."
}
