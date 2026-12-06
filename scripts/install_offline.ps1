<#
.SYNOPSIS
    폐쇄망(오프라인) Windows PC에서 offline_wheels 폴더를 이용해 .venv를 설치합니다.
.DESCRIPTION
    외부 인터넷 연결 없이 미리 반입한 휠 묶음(offline_wheels)으로 Python 3.12 가상환경을 구성합니다.
    AI 시맨틱 모드를 사용하려면 별도로 다운로드·보정한 models\Unlimited-SVG 폴더를 프로젝트 루트에 배치해야 합니다.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\install_offline.ps1
    powershell -ExecutionPolicy Bypass -File scripts\install_offline.ps1 -WheelDir offline_wheels_cu124 -PythonPath "C:\Python312\python.exe"
#>
param(
    [string]$WheelDir = "offline_wheels",
    [string]$PythonPath = ""
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:UV_OFFLINE = "1"
$env:UV_PYTHON_DOWNLOADS = "never"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"

$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $projectRoot

try {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "uv.exe를 찾을 수 없습니다. 폐쇄망 PC에 uv.exe를 반입해 PATH에 등록한 뒤 다시 실행하세요."
    }

    if (-not (Test-Path $WheelDir)) {
        throw "오프라인 휠 폴더를 찾을 수 없습니다: $WheelDir"
    }
    $absWheelDir = (Resolve-Path $WheelDir).Path
    $reqPath = Join-Path $absWheelDir "requirements-offline.txt"
    if (-not (Test-Path $reqPath)) {
        throw "requirements-offline.txt를 찾을 수 없습니다: $reqPath (scripts\prepare_offline_bundle.ps1로 생성하세요)"
    }

    $pyTarget = if ($PythonPath) { $PythonPath } else { "3.12" }

    Write-Host "=========================================================="
    Write-Host "  SVG_make 오프라인 설치 시작 (네트워크 비활성화)"
    Write-Host "  Python   : $pyTarget"
    Write-Host "  휠 폴더  : $absWheelDir"
    Write-Host "=========================================================="

    uv venv .venv --python $pyTarget --clear --offline
    if ($LASTEXITCODE -ne 0) {
        throw ".venv 생성에 실패했습니다. 로컬 Python 3.12 경로를 -PythonPath 옵션으로 지정해 보세요."
    }

    Write-Host "`n[1/3] 오프라인 휠 패키지 설치 중..."
    uv pip install --python .venv --offline --no-index --find-links $absWheelDir -r $reqPath
    if ($LASTEXITCODE -ne 0) {
        throw "오프라인 패키지 설치에 실패했습니다."
    }

    Write-Host "`n[2/3] svg-make 로컬 패키지(editable) 등록 중..."
    uv pip install --python .venv --offline --no-index --find-links $absWheelDir --no-build-isolation --no-deps -e .
    if ($LASTEXITCODE -ne 0) {
        throw "svg-make 패키지 등록에 실패했습니다."
    }

    Write-Host "`n[3/3] 설치 환경 및 GPU/VTracer/모델 상태 진단 중..."
    & ".venv\Scripts\python.exe" "scripts\check_env.py"
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "환경 진단에서 일부 항목이 실패했습니다. 위 로그를 확인해 주세요."
    }
    else {
        Write-Host "`n[완료] 오프라인 설치가 완료되었습니다. run_gui.bat을 실행하여 스튜디오를 시작하세요."
    }
}
finally {
    Pop-Location
}
