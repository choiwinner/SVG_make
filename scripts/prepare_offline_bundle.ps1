<#
.SYNOPSIS
    폐쇄망(오프라인) Windows PC 반입용 Python 3.12 휠 묶음(offline_wheels)을 생성합니다.
.DESCRIPTION
    인터넷이 연결된 Windows PC에서 실행하세요.
    RTX 30xx/40xx(드라이버 551.61+) 대상은 -CudaTarget cu124,
    RTX 50xx 또는 드라이버 572.x+ 통합 배포는 -CudaTarget cu128을 선택합니다.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\prepare_offline_bundle.ps1 -CudaTarget cu124
    powershell -ExecutionPolicy Bypass -File scripts\prepare_offline_bundle.ps1 -CudaTarget cu128 -OutputDir offline_wheels_cu128
#>
param(
    [ValidateSet("cu124", "cu128")]
    [string]$CudaTarget = "cu124",
    [string]$OutputDir = "offline_wheels"
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "0"

$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $projectRoot

try {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "uv 명령을 찾을 수 없습니다. 먼저 'winget install astral-sh.uv'로 uv를 설치해 주세요."
    }

    New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
    $absOut = (Resolve-Path $OutputDir).Path
    $reqPath = Join-Path $absOut "requirements-offline.txt"

    if ($CudaTarget -eq "cu124") {
        $torchSpecs = @("torch==2.6.0+cu124", "torchvision==0.21.0+cu124")
        $extraIndex = "https://download.pytorch.org/whl/cu124"
    }
    else {
        $torchSpecs = @("torch", "torchvision")
        $extraIndex = "https://download.pytorch.org/whl/cu128"
    }

    Write-Host "=========================================================="
    Write-Host "  오프라인 휠 묶음 생성 시작 (대상: Windows x64 / Python 3.12 / $CudaTarget)"
    Write-Host "  저장 경로: $absOut"
    Write-Host "=========================================================="

    # 1단계: PyPI CPU용 torch가 섞이지 않도록 PyTorch CUDA 전용 인덱스에서만 torch/torchvision 확보
    Write-Host "`n[1/2] PyTorch CUDA ($CudaTarget) 휠 다운로드 중..."
    uv run --with pip --no-project --python 3.12 python -m pip download `
        --dest $absOut `
        --only-binary=:all: `
        --python-version 3.12 `
        --platform win_amd64 `
        --implementation cp `
        --no-deps `
        --index-url $extraIndex `
        $torchSpecs[0] $torchSpecs[1]

    if ($LASTEXITCODE -ne 0) {
        throw "PyTorch CUDA ($CudaTarget) 휠 다운로드에 실패했습니다 (종료 코드: $LASTEXITCODE)."
    }

    # 다운로드된 정확한 +cu124 / +cu128 버전 문자열 추출 (PyPI CPU용 torch 재다운로드 방지)
    $torchWhl = Get-ChildItem -Path $absOut -Filter "torch-*+$CudaTarget-*.whl" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    $tvWhl = Get-ChildItem -Path $absOut -Filter "torchvision-*+$CudaTarget-*.whl" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $torchWhl -or -not $tvWhl) {
        throw "다운로드된 $CudaTarget torch/torchvision 휠 파일을 확인할 수 없습니다."
    }
    $torchVer = ($torchWhl.Name -split "-")[1]
    $tvVer = ($tvWhl.Name -split "-")[1]

    # pyproject.toml의 필수 의존성 + 오프라인 editable 설치용 빌드 백엔드(hatchling) + 테스트 도구
    $reqLines = @(
        "torch==$torchVer",
        "torchvision==$tvVer",
        "transformers==4.46.3",
        "tokenizers==0.20.3",
        "safetensors",
        "accelerate",
        "bitsandbytes>=0.45",
        "einops",
        "addict",
        "easydict",
        "pillow",
        "requests",
        "huggingface_hub",
        "tqdm",
        "numpy",
        "fastapi>=0.115",
        "uvicorn>=0.32",
        "python-multipart>=0.0.12",
        "vtracer>=1.0.0",
        "opencv-python-headless>=4.10",
        "hatchling",
        "editables",
        "pytest",
        "httpx"
    )

    [System.IO.File]::WriteAllLines($reqPath, $reqLines, [System.Text.UTF8Encoding]::new($false))

    Write-Host "`n[2/2] 나머지 의존성 및 전이 패키지 휠 다운로드 중..."
    uv run --with pip --no-project --python 3.12 python -m pip download `
        --dest $absOut `
        --only-binary=:all: `
        --python-version 3.12 `
        --platform win_amd64 `
        --implementation cp `
        --extra-index-url $extraIndex `
        -r $reqPath

    if ($LASTEXITCODE -ne 0) {
        throw "휠 다운로드 중 오류가 발생했습니다 (종료 코드: $LASTEXITCODE)."
    }

    $wheelCount = (Get-ChildItem -Path $absOut -Filter "*.whl").Count
    $manifestPath = Join-Path $absOut "manifest.txt"
    $manifest = @(
        "SVG_make Offline Wheel Bundle",
        "CreatedAt: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')",
        "CudaTarget: $CudaTarget",
        "PythonTarget: 3.12 (win_amd64)",
        "WheelCount: $wheelCount",
        "",
        "[폐쇄망 반입 체크리스트]",
        "1. SVG_make 저장소 소스 (git clone 또는 압축본)",
        "2. 이 $OutputDir 폴더 (휠 파일 일체)",
        "3. Python 3.12 (64-bit) 설치파일 및 uv.exe",
        "4. AI 모드 사용 시: models/Unlimited-SVG/ 폴더 (메타데이터 보정 완료본, .orig 제외)"
    )
    [System.IO.File]::WriteAllLines($manifestPath, $manifest, [System.Text.UTF8Encoding]::new($false))

    Write-Host ""
    Write-Host "[완료] 총 ${wheelCount}개의 휠 파일을 $absOut 에 저장했습니다."
    Write-Host "폐쇄망 PC에서는 아래 명령으로 오프라인 설치를 진행하세요:"
    Write-Host "  powershell -ExecutionPolicy Bypass -File scripts\install_offline.ps1 -WheelDir $OutputDir"
}
finally {
    Pop-Location
}
