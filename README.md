# Unlimited-SVG Studio (Windows Native GPU & Offline Precision Vectorizer)

정밀 CAD·기술 도면과 이미지를 **WSL2·Docker·외부 CDN 없이 Windows 로컬/폐쇄망 환경**에서 고품질 SVG 벡터로 변환하는 통합 CLI 및 웹 스튜디오 GUI입니다.

- **정밀 트레이싱 (`VTracer 1.0.0` + `OpenCV`, GUI 기본값)**: GPU/VRAM 없이 CPU에서 **0.1~1.5초** 만에 CAD 도면의 미세 선·치수·기호를 생략 없이 벡터화하고, 실제 장비·부품 사진도 **`PPT 기술 일러스트`**(실키 셀-쉐이딩 컬러 + 2단계 굵기 외곽선)로 깔끔하게 변환합니다.
- **AI 시맨틱 & 하이브리드 (`baidu/Unlimited-SVG`, GPU)**: 6GB VRAM(RTX 4050)부터 8GB(RTX 3070)·16GB+(RTX 5070 Ti / 4090 / 5090)까지 **실제 GPU VRAM을 자동 감지**해 메모리 오프로딩 없이 최적화하며, **`하이브리드 정밀 외곽 보정`**으로 AI의 금속 그라디언트·시맨틱 레이어에 정밀 실루엣 클리핑·고대비 마킹·2단계 외곽선을 1:1 결합합니다.

---

## 주요 기능

- **이중 변환 엔진 + 엔진별 안내 가이드**
  - **`정밀 트레이싱 (VTracer)` (기본)**: CAD 도면 원본 선·치수·기호 100% 보존 + 색상별 자동 레이어 분리, 그리고 실제 장비/부품 사진용 **`PPT 기술 일러스트 (`ppt_illustration`)`**(실키 셀-쉐이딩 컬러 + 2단계 굵기 외곽선·실루엣 클리핑 합성), **`PPT 제품 일러스트 (`ppt_photo`)`**, **`PPT 기술 도식 (`ppt_lineart`)`** 프리셋 제공
  - **`AI 시맨틱 (Unlimited-SVG)`**: 시맨틱 레이어(`gold-memory-chip`, `dimensions` 등) 및 편집 가능한 `<text>`·도형 구조화, 그리고 **`하이브리드 정밀 외곽 보정`**(실키 셀-쉐이딩 입력 정제 + 정밀 실루엣 `<clipPath>` 외곽 절삭 + AI 오타 `<text>` 제거 + 고대비 마킹·2단계 외곽선 1:1 합성) 지원
- **도면·사진 전처리 강화 및 ROI 영역 크롭 (두 엔진 공통)**
  - **ROI 영역 드래그 크롭**: 입력 미리보기 위에서 핵심 부품 영역만 드래그해 확대 입력 — 복잡한 제품 사진에서 AI/트레이싱 세부 정밀도 대폭 향상
  - **자동 여백 크롭 (`Auto-Crop`)**: AutoCAD 다크 화면·스캔 PDF·제품 사진의 빈 여백을 자동 제거해 본체를 캔버스에 꽉 채움
  - **얇은 선 선명화 · 저해상도 2× 보강**: 저해상도 캡처(`< 1600px`)의 1px CAD 선 뭉개짐 방지
  - **다크 배경 → 흰 배경 반전**: AutoCAD 어두운 화면(`#22292f`)을 순백 배경·고대비 선으로 변환
- **PPT 발표·컨셉 제안용 원클릭 편집 & 마감 컨트롤**
  - **PPT 발표 스타일 4종 즉시 전환**: `원본` / `라인아트` / `모노톤` / `블루프린트` + `배경 제외 (투명)` + **`소프트 그림자` (PPT 띄움 효과)** 토글
  - **실시간 선화 마감 슬라이더**: `선화 강도 (0~100%)` 및 `외곽선 굵기 (0~2.5×)` 실시간 조절 (`ppt_illustration` / `ppt_lineart` 결과에서 즉시 활성화)
  - **핵심 부품 강조 (`★`)**: 선택한 레이어만 원본 컬러로 강조하고 나머지 부품은 모노톤·24% 투명도로 흐려 컨셉 제안 슬라이드 시선 집중 효과 구현
  - **SVG `<text>` 오타 원클릭 편집기**: AI가 생성한 텍스트 오타(예: `IBM`→`HBM`, `Teb`→`TSE`)를 우측 패널에서 실시간 수정
  - **투명 PNG 클립보드 복사 (`Ctrl+V`) & 저장**: 현재 스타일·강조·텍스트 수정이 반영된 2048px 투명 배경 PNG를 클립보드에 바로 복사해 PowerPoint에 즉시 붙여넣기
  - **PowerPoint 호환 SVG 저장 (`/api/export/ppt-svg`, `--ppt-svg`)**: PPT '도형으로 변환' 시 깨지기 쉬운 `<use>`를 실제 `<g>` 도형으로 인라인 전개하고 `<pattern>`을 안전 평탄화·배경 제거하여 저장
- **메모리 자동 최적화 & 오프로딩 원천 차단 (6GB ~ 32GB GPU)**
  - **`ChunkedDynamicCache` (청크 사전할당 KV 캐시)**: 기본 `DynamicCache`의 매 토큰 `torch.cat` 단편화(10K+ 토큰에서 `reserved VRAM` 폭증 → Windows Sysmem Fallback 유발)를 차단하여 30K 장문 생성에서도 고속 유지 (`P6`=1024 / `P8~P12`=2048 청크 자동 적용)
  - **SAM 청크 Attention 런타임 패치**: 2048×2048 입력 시 발생하는 ~6.4GB 상대위치 bias OOM을 원본 대비 오차 `0.0`(비트 일치)으로 `0.63 GiB`까지 절감
  - **MoE Expert 선택 양자화**: 비전 인코더(SAM+CLIP)와 `lm_head`·어텐션은 BF16 보존, 2,112개 routed experts만 NF4/INT8 양자화
  - **비전 타워 CPU 오프로드 & 연속 실행 VRAM 보정**: 2회차 연속 실행 시 이미 로드된 모델의 `reserved VRAM`을 실효 여유 VRAM에 합산해 `auto` 프로파일 오하향 방지
- **완전 폐쇄망(오프라인) 완결 구조**
  - HTML/CSS/JS 내 **외부 CDN·웹폰트·외부 스크립트 의존성 `0건`** (모든 에셋 로컬 서빙 + 시스템 폰트)
  - 모델 로드 시 `local_files_only=True` 및 `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` 기본 적용으로 방화벽 차단 환경에서도 네트워크 타임아웃 없이 즉시 실행
  - `opencv-python-headless`·`vtracer`·`torch` 등 모든 패키지를 `prepare_offline_bundle.ps1`로 휠 묶음화하고 `check_env.py`로 자동 점검
- **웹 스튜디오 GUI (`Unlimited-SVG Studio`)**
  - 드래그 앤 드롭, 클릭 업로드, **`Ctrl+V` 클립보드 붙여넣기**, `samples/` 원클릭 로드
  - **4종 뷰어 & 동기화 줌/팬**: 슬라이더 겹쳐보기(Before/After), 나란히 비교, SVG 단독 보기, SVG 소스 코드
  - **SVG 레이어 인스펙터**: AI 시맨틱 레이어와 VTracer 색상 레이어 모두 표시/숨김 실시간 토글, 단독 보기(`S`), 개별 `.svg` 다운로드, 선택 조합 `.svg` 저장, **일괄 `.zip` 내보내기**, 로컬 `outputs/.../layers/` 분리 저장
  - **실시간 SSE 진행률 · 소요 시간(`분/초`) 표시 & 안전한 중단**: 변환 진행 배너·메트릭 바·히스토리 카드 모두 소요 시간 표시
- **AI 안정성 가드 (반복 루프 자동 중단 · XML 자동 보정)**
  - **`RepetitionLoopStoppingCriteria`**: AI 디코딩 중 동일 토큰 패턴 반복 루프(주기 1~24토큰, 160토큰 연속)를 실시간 감지해 수 초 내 조기 중단(`repetition_loop`)
  - **`repair_svg_xml()`**: 닫는 태그 직전 미종료 속성 따옴표·단독 `&`·중복 속성 등 경미한 XML 오타를 보수적으로 자동 보정
  - **GUI 오류 진단 카드 & 사진+`Temp 0.0` 사전 경고**: 실패 항목 클릭 시 원인 분석과 원클릭 프리셋 전환 버튼 제공

---

## 1. 시스템 요구 사항

| 항목 | VTracer 정밀 트레이싱 모드 | AI 시맨틱 모드 (`Unlimited-SVG`) |
|---|---|---|
| **OS** | Windows 10 / 11 (64-bit) | Windows 10 / 11 (64-bit) |
| **GPU** | **불필요** (CPU Rust 엔진) | NVIDIA GeForce **RTX 30xx / 40xx / 50xx** (BF16 지원, VRAM 6GB 이상) |
| **시스템 RAM** | 4GB 이상 | **16GB 이상** 권장 (모델 로드, 메타데이터 보정, 비전 CPU 오프로드) |
| **디스크 여유 공간** | ~100MB | **15GB 이상** (모델 ~6.2GB + `.venv` ~4GB, 메타데이터 보정 시 임시 ~7GB 추가) |
| **패키지 도구** | [`uv`](https://docs.astral.sh/uv/) (`winget install astral-sh.uv`) | [`uv`](https://docs.astral.sh/uv/) + Python 3.12 |

---

## 2. GPU 시리즈별 온라인 설치 가이드 (RTX 30xx / 40xx / 50xx)

> **중요**: Windows에서 일반 PyPI의 `torch`는 **CPU 전용 빌드**입니다. 반드시 GPU 아키텍처에 맞는 CUDA 휠을 사용해야 합니다.

### 공통 사전 준비
```powershell
git clone <이 저장소 URL>
cd SVG_make
```

### A. RTX 30xx (RTX 3070 등 `sm_86`) 및 RTX 40xx (RTX 4050 등 `sm_89`)
- **필요 드라이버**: NVIDIA 드라이버 **551.61 이상** (CUDA 12.4 호환)
- 기본 `pyproject.toml` / `uv.lock`이 CUDA 12.4(`torch==2.6.0+cu124`) + `vtracer==1.0.0` + `opencv-python-headless`로 고정되어 있어 한 줄로 끝납니다.

```powershell
# 1. 가상환경(.venv) 생성 및 CUDA 12.4 PyTorch + VTracer + OpenCV + 전체 의존성 설치
uv sync --python 3.12

# 2. GPU · CUDA · BF16 · bitsandbytes · VTracer · OpenCV · 로컬 모델 진단
.venv\Scripts\python.exe scripts\check_env.py
```

### B. RTX 50xx (RTX 5070 Ti 등 Blackwell `sm_120`) 또는 드라이버 572+ 통합 환경
- **필요 드라이버**: NVIDIA 드라이버 **572.x 이상** (CUDA 12.8+ 지원)
- **주의**: PyTorch 2.6 `cu124` 빌드에는 Blackwell(`sm_120`) 커널이 없어 오류가 발생합니다. 반드시 **CUDA 12.8 (`cu128`)** 빌드로 교체해야 합니다.
- *(참고: `torch 2.11.0+cu128`은 `sm_75 / sm_80 / sm_86 / sm_90 / sm_100 / sm_120`을 포함하므로, 드라이버 572.x 이상이라면 RTX 3070 / 4050 / 5070 Ti 3대 모두 `cu128` 단일 빌드로 통일할 수도 있습니다. 단, 구버전 드라이버 551~566을 쓰는 3070/4050 PC는 A안의 `cu124`를 사용하세요.)*

```powershell
# 1. 기본 의존성 설치 (transformers==4.46.3, vtracer==1.0.0, opencv-python-headless 등)
uv sync --python 3.12

# 2. PyTorch / torchvision을 Blackwell(sm_120) 지원 cu128 빌드로 교체
uv pip install --python .venv --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. torch+cu128을 건드리지 않고 bitsandbytes만 최신 버전 확인/업그레이드
uv pip install --python .venv --upgrade-package bitsandbytes bitsandbytes

# 4. sm_120 · VTracer · OpenCV · 로컬 모델 환경 진단
.venv\Scripts\python.exe scripts\check_env.py
```

> **RTX 50xx 실행 시 주의**: `uv run ...`을 그냥 실행하면 `uv.lock`의 `cu124` 버전으로 자동 다운그레이드될 수 있습니다. RTX 50xx에서는 반드시 **`run_gui.bat`**, **`.venv\Scripts\python.exe ...`**, 또는 **`uv run --no-sync ...`**로 실행하세요.

---

## 3. 폐쇄망(오프라인) 배포 및 설치 가이드

이 프로젝트는 **외부 CDN·웹폰트 의존성이 전혀 없으며**, 런타임에서 `local_files_only=True` 및 `HF_HUB_OFFLINE=1`이 기본 적용되어 외부 인터넷이 완전히 차단된 환경에서도 지연이나 오류 없이 동작합니다.

> **Git 저장소와 반입 파일 안내**: `.gitignore`에 의해 대용량 모델(`models/`)과 오프라인 휠(`offline_wheels*/`), `.venv/`는 Git에 올라가지 않습니다. 폐쇄망 PC에서는 **소스 외에 휠 묶음과 모델 폴더를 별도 반입**해야 합니다. (`.venv` 폴더를 다른 PC로 통째 복사하면 `pyvenv.cfg` 절대 경로가 깨지므로 반드시 아래 절차로 설치하세요.)

### 1단계: 인터넷 연결 PC에서 반입 파일 준비

```powershell
# A. 오프라인 휠 묶음 생성 (RTX 3070 / 4050 대상: cu124)
powershell -ExecutionPolicy Bypass -File scripts\prepare_offline_bundle.ps1 -CudaTarget cu124 -OutputDir offline_wheels_cu124

#    (RTX 50xx 또는 드라이버 572.x+ 통합 배포 대상: cu128)
powershell -ExecutionPolicy Bypass -File scripts\prepare_offline_bundle.ps1 -CudaTarget cu128 -OutputDir offline_wheels_cu128

# B. AI 시맨틱 모드를 쓸 경우: 모델 다운로드 및 safetensors 메타데이터 사전 보정
powershell -ExecutionPolicy Bypass -File scripts\download_model.ps1
.venv\Scripts\python.exe scripts\fix_safetensors_metadata.py
#    보정 확인 후 백업 파일(models\Unlimited-SVG\model-00001-of-000001.safetensors.orig, ~6.2 GiB) 삭제
```

### 2단계: 폐쇄망 PC 반입 체크리스트
1. `SVG_make` 프로젝트 소스 (Git 또는 압축본)
2. 생성된 `offline_wheels_cu124` (또는 `offline_wheels_cu128`) 폴더 — `torch`·`transformers`·`bitsandbytes`·`vtracer`·`opencv-python-headless`·`fastapi` 등 전체 휠 포함
3. Windows 64-bit **Python 3.12** 설치파일 및 **`uv.exe`**
4. *(AI 시맨틱 / 하이브리드 AI 모드 사용 시)* 메타데이터 보정이 끝난 **`models\Unlimited-SVG\`** 폴더 (~6.2 GiB)
   - *(VTracer 정밀 트레이싱·`PPT 기술 일러스트`·`PPT 기술 도식`만 사용할 경우 GPU·`models\` 폴더 없이도 즉시 실행 가능)*

### 3단계: 폐쇄망 PC에서 오프라인 설치 및 실행

```powershell
# 1. 오프라인 휠 묶음으로 .venv 생성 + 의존성 설치 + 자동 환경 진단 (네트워크 0%)
powershell -ExecutionPolicy Bypass -File scripts\install_offline.ps1 -WheelDir offline_wheels_cu124

#    (로컬 Python 3.12 경로를 직접 지정해야 할 경우)
powershell -ExecutionPolicy Bypass -File scripts\install_offline.ps1 -WheelDir offline_wheels_cu124 -PythonPath "C:\Python312\python.exe"

# 2. 보정된 models\Unlimited-SVG 폴더를 프로젝트 루트에 배치한 뒤 GUI 실행
run_gui.bat
```

---

## 4. 모델 다운로드 및 메타데이터 보정 (온라인 PC)

AI 시맨틱 모드용 모델 가중치(`baidu/Unlimited-SVG`, 약 6.7GB)는 용량 문제로 Git에 포함되지 않으므로 최초 1회 로컬에 다운로드해야 합니다.

```powershell
# 1. Hugging Face에서 models/Unlimited-SVG 폴더로 다운로드 (자동 재시도·이어받기 내장)
powershell -ExecutionPolicy Bypass -File scripts\download_model.ps1

# 2. safetensors 메타데이터 점검 및 자동 보정 (원본 shard에 메타데이터가 누락된 경우 필수)
.venv\Scripts\python.exe scripts\fix_safetensors_metadata.py
```

### 메타데이터 보정 안내
- 원본 `baidu/Unlimited-SVG`의 `model-00001-of-000001.safetensors`는 메타데이터가 `None`으로 배포되어 `transformers==4.46.3` 양자화 로드 시 오류가 발생합니다.
- `fix_safetensors_metadata.py`는 원본을 `.orig`로 백업한 뒤 `{'format': 'pt'}` 메타데이터를 추가해 다시 저장합니다(피크 RAM 약 7GB, 임시 디스크 약 7GB 필요).
- 추론이 정상 동작하는 것을 확인한 후 **`models\Unlimited-SVG\model-00001-of-000001.safetensors.orig`** 파일은 삭제하여 약 6.2 GiB를 회수할 수 있습니다.
- 다운로드가 자주 끊길 경우 `-MaxRetries 30`을 지정하거나, [Hugging Face](https://huggingface.co/baidu/Unlimited-SVG) / [ModelScope](https://modelscope.cn/models/baidu/Unlimited-SVG)에서 수동 다운로드해 `models/Unlimited-SVG/`에 넣고 `fix_safetensors_metadata.py`만 실행하면 됩니다.

---

## 5. 사용 방법

### 5.1 GUI 스튜디오 (추천)

1. 프로젝트 루트의 **`run_gui.bat`** 파일을 더블클릭합니다.
   - 또는 터미널에서 `.venv\Scripts\python.exe -m svg_make.gui.server` 실행
2. 브라우저에서 http://127.0.0.1:7860 이 자동으로 열립니다.
3. 좌측 패널에서 이미지를 드래그·클릭·`Ctrl+V`로 불러온 뒤 필요하면 **`영역 크롭`** 버튼으로 핵심 부품 영역만 드래그 지정하고 **변환 엔진**을 선택합니다:
   - **`정밀 트레이싱 (VTracer)` (기본 추천)**: CAD 도면(`컬러 CAD 도면`, `흑백 도면`) 및 실제 장비·부품 사진(**`PPT 기술 일러스트 (컬러+선화)`**, `PPT 제품 일러스트`, `PPT 기술 도식 (라인아트)`)을 **0.1~1.5초** 만에 형상·글자 왜곡 없이 벡터화
   - **`AI 시맨틱 (Unlimited-SVG)`**: `<rect>`·`<circle>`·편집 가능한 `<text>` 및 부품별 의미 단위 레이어 재구성이 필요할 때 선택. 실사 사진에는 **`사진 · 일러스트 (Temp 0.6)`** + **`하이브리드 정밀 외곽 보정`**(실루엣 클리핑 + 정밀 마킹·2단계 외곽선 합성, `AI 오타 <text> 제거` 선택 가능)을 권장합니다.
4. 필요에 따라 **도면 전처리 강화**(`자동 여백 크롭`, `얇은 선 선명화·2× 보강 (도면용)`, `다크 배경 → 흰 배경 반전`)를 켜고 **SVG로 변환하기**를 누릅니다.
5. 변환 완료 후:
   - 상단 탭에서 **슬라이더 비교 / 나란히 보기 / SVG 단독 / SVG 코드** 전환 (마우스 휠 확대·드래그 이동)
   - 우측 **PPT 발표 스타일 & SVG 레이어** 패널에서:
     - `원본` / `라인아트` / `모노톤` / `블루프린트` 스타일 전환, `배경 제외 (투명)` 및 **`소프트 그림자` (PPT 띄움 효과)** 토글
     - **`선화 강도 (0~100%)`** 및 **`외곽선 굵기 (0~2.5×)`** 실시간 슬라이더 조절 (`PPT 기술 일러스트` / `하이브리드 AI` / `라인아트`에서 자동 활성화)
     - 레이어별 표시 토글, **핵심 부품 강조(`★`)**, 단독 보기(`S`), **`텍스트 오타 수정`**(SVG에 `<text>`가 있을 때 자동 표시)
     - **`PPT 투명 PNG 복사`**(클릭 후 PowerPoint에서 `Ctrl+V`), **`PNG 저장`**, **`PPT 호환 SVG 저장`**(`<use>` 인라인·`<pattern>` 정리), 선택 SVG / 일괄 `.zip` / 로컬 폴더 분리 저장
   - 하단 히스토리 카드와 메트릭 바에서 **엔진·패스/토큰 수·소요 시간(`분/초`)**을 비교

### 5.2 CLI 실행

```powershell
# [VTracer 정밀 트레이싱] 컬러 AutoCAD 도면 (자동 크롭 + 선 선명화/2× 보강 + 색상별 레이어 분리, 0.3초)
.venv\Scripts\python.exe -X utf8 -m svg_make samples\switch_box.png --engine vtracer --trace-preset cad_color --auto-crop --enhance-lines --split-layers

# [VTracer 정밀 트레이싱] 흑백 기계·건축 도면 / 스캔 PDF (다크 배경 자동 반전 포함)
.venv\Scripts\python.exe -X utf8 -m svg_make samples\cad_drawing.png --engine vtracer --trace-preset cad_bw --auto-crop --enhance-lines --split-layers

# [AI 시맨틱] 실행 전 현재 GPU 프로파일과 예상 VRAM 확인 (모델 로드 없음)
.venv\Scripts\python.exe -X utf8 -m svg_make samples\cad_drawing.png --dry-run

# [AI 시맨틱] CAD / 도면 변환 (자동 크롭 + 선명화 + 2048px, temperature=0.0, 레이어 분리)
.venv\Scripts\python.exe -X utf8 -m svg_make samples\cad_drawing.png --engine ai --preset cad --auto-crop --enhance-lines --split-layers

# [VTracer PPT 기술 일러스트] 실제 장비·부품 사진 → 실키 셀-쉐이딩 컬러 + 2단계 굵기 외곽선 합성 (추천)
.venv\Scripts\python.exe -X utf8 -m svg_make samples\die_carrier.jpg --engine vtracer --trace-preset ppt_illustration --auto-crop --drop-background --ppt-svg

# [VTracer PPT 제품 일러스트] 실제 장비·부품 사진 → 노이즈 제거 플랫 벡터 + PPT 호환 SVG 저장
.venv\Scripts\python.exe -X utf8 -m svg_make samples\die_carrier.jpg --engine vtracer --trace-preset ppt_photo --auto-crop --drop-background --ppt-svg

# [VTracer PPT 기술 도식] 실제 장비·부품 사진 → 특허/매뉴얼 스타일 흑백 라인아트 SVG
.venv\Scripts\python.exe -X utf8 -m svg_make samples\die_carrier.jpg --engine vtracer --trace-preset ppt_lineart --auto-crop --drop-background

# [AI 시맨틱 하이브리드] 실키 입력 정제 + 정밀 실루엣 클리핑 + 2단계 외곽선·고대비 마킹 1:1 합성
.venv\Scripts\python.exe -X utf8 -m svg_make samples\die_carrier.jpg --engine ai --preset photo --auto-crop --hybrid-guide --ppt-svg --split-layers

# [AI 시맨틱] 핵심 부품 영역만 ROI 크롭해 확대 추론 + PPT 호환 정리 SVG(output_ppt.svg) 추가 저장
.venv\Scripts\python.exe -X utf8 -m svg_make samples\die_carrier.jpg --engine ai --preset photo --roi 0.1,0.1,0.8,0.8 --ppt-svg --split-layers

# 폴더 내 이미지 일괄 변환
.venv\Scripts\python.exe -X utf8 -m svg_make samples --engine vtracer --trace-preset cad_color --auto-crop --enhance-lines --out outputs
```

#### 주요 CLI 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--engine` | `ai` | 변환 엔진 (`ai` = Unlimited-SVG GPU / `vtracer` = 정밀 트레이싱 CPU) |
| `--trace-preset` | `cad_color` | VTracer 프리셋 (`cad_color`, `cad_bw`, `ppt_illustration`, `ppt_photo`, `ppt_lineart`, `detailed_color`) |
| `--trace-mode` | 프리셋 따름 | VTracer 곡선 모드 (`spline`, `polygon`, `pixel`) |
| `--filter-speckle` | `2` | VTracer 잡티 제거 최소 픽셀 수 |
| `--max-colors` | 자동 | VTracer 최대 색상 수 제한 |
| `--drop-background` | 비활성화 | VTracer 출력에서 `background` 레이어 제거 (투명 배경 SVG) |
| `--auto-crop` | 비활성화 | 단색/다크 여백 자동 트림 (GUI에서는 기본 ON) |
| `--enhance-lines` | 비활성화 | 도면 얇은 선 선명화 및 저해상도 2× 보강 (GUI에서는 기본 ON) |
| `--invert-dark` | 비활성화 | AutoCAD 다크 배경을 순백 배경·고대비 선으로 자동 반전 |
| `--profile` | `auto` | AI 모드 VRAM 프로파일 (`auto`, `P6`, `P8`, `P10`, `P12`) |
| `--quant` | 프로파일 기본 | AI 모드 양자화 강제 지정 (`nf4`, `int8`, `bf16`) |
| `--sam-chunk` | 프로파일 기본 | SAM global attention 쿼리 청크 행 수 (`512`, `1024`, `2048`, `4096`) |
| `--max-new-tokens` | `30000` | AI 모드 최대 생성 토큰 수 |
| `--no-offload-vision` | 비활성화 | AI 모드 비전 타워 CPU 오프로드 비활성화 |
| `--resolution` | `2048` | AI 모드 입력 해상도 (`2048` 권장 / `1024` 테스트용) |
| `--preset` | `cad` | AI 모드 temperature 프리셋 (`cad`/`chart`/`diagram`=0.0, `photo`=0.6) |
| `--split-layers` | 비활성화 | 최상위 `<g id="...">` 레이어를 `outputs/<stem>/layers/`에 개별 SVG로 저장 |
| `--roi` | 없음 | 정규화 크롭 영역 `X,Y,W,H` (0~1 범위, 예: `0.1,0.1,0.8,0.8`) |
| `--ppt-svg` | 비활성화 | `<use>` 인라인·`<pattern>` 정리된 `output_ppt.svg`를 추가 저장 |
| `--hybrid-guide` | 비활성화 | AI 모드에서 실루엣 클리핑 + 2단계 외곽선·고대비 마킹 하이브리드 합성 적용 |
| `--keep-ai-text` | 비활성화 | `--hybrid-guide` 사용 시 AI `<text>`를 제거하지 않고 유지 |
| `--dry-run` | 비활성화 | AI 모드에서 모델 로드 없이 GPU 프로파일 및 예상 VRAM만 출력 |

---

## 6. GPU 시리즈 · VRAM별 최적화 및 메모리 오프로딩 방지 가이드

AI 시맨틱 모드는 GPU 제품명이 아니라 **실제 총 VRAM과 실효 여유 VRAM(`effective_free_gb`)**을 감지하여 4개 프로파일 중 하나를 자동 선택합니다.

### 6.1 자동 VRAM 프로파일 표

| 프로파일 | 총 VRAM 기준 | 양자화 (MoE Experts) | 비전 오프로드 | SAM 청크 | KV 캐시 청크 | 예상 피크 (Prefill / Decode 30K) |
|---|---|---|---|---:|---:|---|
| **P6** | < 7.0 GiB | NF4 (4bit) | 사용 | 1024 | **1024** (~60 MiB) | ~4.30 / ~4.86 GiB |
| **P8** | 7.0 ~ 9.5 GiB | INT8 (8bit) | 사용 | 2048 | **2048** (~120 MiB) | ~5.81 / ~5.99 GiB |
| **P10** | 9.5 ~ 11.5 GiB | BF16 (무손실) | 사용 | 2048 | **2048** (~120 MiB) | ~8.00 / ~8.18 GiB |
| **P12** | ≥ 11.5 GiB | BF16 (무손실) | 미사용 | 4096 | **2048** (~120 MiB) | ~8.75 / ~8.93 GiB |

### 6.2 대표 GPU별 권장 운영 세팅 (RTX 4050 · 3070 · 5070 Ti)

| GPU 모델 | VRAM | 자동 프로파일 | 속도 유지 및 메모리 오프로딩 방지 권장 세팅 |
|---|---:|---|---|
| **RTX 4050 Laptop** | 6GB | `P6` (NF4) | **전원 어댑터 연결 + 최고 성능 모드 필수** (배터리 모드 시 28W 제한으로 속도 급감). `ChunkedDynamicCache(1024)` + 비전 오프로드로 20K~30K 장문에서도 오프로딩 방지. 브라우저/게임 종료로 여유 VRAM 5.0 GiB 이상 확보 권장. |
| **RTX 3070 / 3060 Ti / 4060 / 5060** | 8GB | `P8` (INT8) | **속도(2~3배 향상) + 오프로딩 완전 차단을 위해 GUI 양자화 `NF4` (`--quant nf4`) 선택 강력 권장!** 기본 `INT8`은 커널 특성상 2~3배 느리고(5~8 tok/s) 30K 장문 시 8GB 경계에 가까움. `NF4`로 바꾸면 피크 ~4.9 GiB로 2 GiB 이상 여유를 남기고 ~20~28 tok/s로 동작. |
| **RTX 3080 10GB** | 10GB | `P10` (BF16) | 무손실 BF16 + 비전 오프로드. 여유 VRAM이 8.8 GiB 미만이면 자동 하향됨. |
| **RTX 3060 12GB / 4070 / 5070** | 12GB | `P12` (BF16) | 무손실 BF16 최고 품질, 비전 오프로드 없이 연속 변환 고속 처리. |
| **RTX 5070 Ti / 4080 / 4090 / 5080 / 5090** | 16~32GB | `P12` (BF16) | 무손실 BF16 + `ChunkedDynamicCache(2048)`로 30K 장문에서도 예약 VRAM ~9~10 GiB 유지, **~38~41 tok/s** 풀스피드 지속. |

### 6.3 메모리 오프로딩(Sysmem Fallback) 원천 차단 체크리스트

1. **청크 사전할당 KV 캐시 (`ChunkedDynamicCache`, 자동 적용됨)**
   - 기존 `DynamicCache`는 매 토큰마다 12개 레이어(24개 텐서)에 `torch.cat`을 호출해 Windows PyTorch에서 10K~17K 토큰 구간 `reserved VRAM`이 16~18 GiB까지 폭증하며 Sysmem Fallback(40 tok/s → 2.8 tok/s)을 유발했습니다.
   - 현재 코드([generation.py](svg_make/generation.py))는 `ChunkedDynamicCache`를 자동 주입하고 레이어 확장 직후 `empty_cache()`를 호출하므로 30K 토큰에서도 KV 캐시 피크 예약 VRAM이 **`~2.05 GiB`**로 억제됩니다.
2. **Windows NVIDIA 드라이버 Sysmem Fallback 비활성화 (6GB/8GB GPU에서 특히 강력 권장)**
   - **NVIDIA 제어판** → **3D 설정 관리** → **프로그램 설정** → `.venv\Scripts\python.exe` 추가 → **CUDA - 시스템 메모리 대체 정책**을 **`시스템 메모리 대체 사용 안 함 (Prefer No Sysmem Fallback)`**으로 변경하세요.
3. **CUDA 메모리 단편화 방지 환경변수 (자동 적용됨)**
   - `run_gui.bat`, `server.py`, `cli.py` 모두 `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128`이 기본 적용됩니다. *(Windows에서는 `expandable_segments:True` 미지원)*
4. **2회차 연속 실행 캐시 선행 정리 & 실효 여유 VRAM 보정 (자동 적용됨)**
   - 2회차 실행 시 비전 타워 GPU 복귀 전에 `gc.collect(); torch.cuda.empty_cache()`를 먼저 수행하고, `auto` 프로파일 판정 시 이미 캐시된 모델의 `reserved_gb`를 합산해 잘못된 프로파일 하향을 막습니다.
5. **신규 PPT·하이브리드 정밀 보정 단계의 추가 VRAM 소모 `0 GiB`**
   - `PPT 기술 일러스트(ppt_illustration)`, `PPT 제품 일러스트(ppt_photo)`, `PPT 기술 도식(ppt_lineart)`, `PPT 호환 SVG 정리`, 그리고 `하이브리드 정밀 외곽 보정`의 실루엣 클리핑·마킹·선화 합성은 모두 CPU(OpenCV + VTracer)에서 **0.1~0.5초** 만에 처리되므로 **RTX 4050(6GB)·RTX 3070(8GB)에서도 VRAM 피크 증가나 오프로딩 부담이 전혀 없습니다.**

---

## 7. 주의 사항

- **`transformers==4.46.3` 버전을 임의로 올리지 마세요**: 모델의 `trust_remote_code` 원격 코드가 4.46 시점의 캐시·어텐션 API(`DynamicCache.from_legacy_cache`, `_prepare_4d_causal_attention_mask`)에 의존합니다.
- **용도별 엔진·프리셋 추천 조합**:
  - **정밀 CAD·회로·기계 도면 (원본 선 100% 보존)**: **`정밀 트레이싱 (VTracer)`** → `컬러 CAD 도면` / `흑백 도면` + `자동 여백 크롭` + `얇은 선 선명화` (0.3~1.5초)
  - **실사 제품/장비 사진 → 깔끔한 PPT 발표용 일러스트 (추천 기본)**: **`정밀 트레이싱 (VTracer)`** → **`PPT 기술 일러스트 (컬러+선화)`** (0.3~0.6초 · 오타/어긋남 0% · 우측 `선화 강도`/`외곽선 굵기`/`소프트 그림자`로 마감 조절)
  - **실사 제품/장비 사진 → 특허·매뉴얼 스타일 흑백 도식**: **`정밀 트레이싱 (VTracer)`** → **`PPT 기술 도식 (라인아트)`** (0.1~0.2초 · `블루프린트` 스타일과 궁합 우수)
  - **고급 금속 그라디언트 + 부품별 `★` 핵심 강조 (표지/컨셉 장표)**: **`AI 시맨틱`** → **`사진 · 일러스트 (Temp 0.6)`** + **`하이브리드 정밀 외곽 보정`** 체크 (외곽 밖 떠다니는 잡티 절삭 + 정밀 로고/선화 1:1 합성)
  - **편집 가능한 `<text>` 차트·다이어그램**: **`AI 시맨틱`** → `차트 · 다이어그램 (Temp 0.0)` + 우측 `텍스트 오타 수정` 활용
- **Git 업로드 시 대용량 차단 확인**:
  - `.gitignore`에 `models/`, `outputs/`, `.venv/`, `offline_wheels*/`, `*.whl`, `*.safetensors`, `*.orig`, `samples/*`가 차단되어 있어 대용량 모델·휠·개인 도면이 실수로 커밋되지 않습니다.

---

## 8. 실측 검증 결과

### A. RTX 5070 Ti (16GB, Blackwell `sm_120`, PyTorch `2.11.0+cu128`, Transformers `4.46.3`)

#### 1) `ChunkedDynamicCache` 단편화 절감 실측 (12레이어 `(1, 10, T, 128)` BF16)

| 캐시 방식 | 생성 토큰 | 소요 시간 | `allocated` | 최종 `reserved` | 피크 `peak_reserved` |
|---|---:|---:|---:|---:|---:|
| 기존 `DynamicCache` | 11,000 | 12.90초 | 0.708 GiB | **4.361 GiB** (6.2배 폭증) | **4.361 GiB** |
| **`ChunkedDynamicCache (2048)`** | **11,000** | **4.20초** (3.1배↓) | 0.708 GiB | **0.725 GiB** (1.02배) | **0.775 GiB** (5.6배↓) |
| **`ChunkedDynamicCache (2048)`** | **20,000** | **7.76초** | 1.317 GiB | **1.334 GiB** | **1.432 GiB** |
| **`ChunkedDynamicCache (2048)`** | **30,000** | **11.46초** | 1.880 GiB | **1.896 GiB** | **2.045 GiB** |

#### 2) 실제 도면 추론 / 트레이싱 실측

| 테스트 유형 | 엔진 / 설정 | 해상도 | 생성량 | 속도 / 소요 시간 | Peak Alloc / Reserved | 결과 |
|---|---|---:|---|---|---:|---|
| 2D 기계 공학 도면 (`2064×2432`) | AI `P12` (BF16) | 2048 | 1,968 토큰 (6 레이어) | **37.8 tok/s** / 69.1초 | 8.15 / 8.81 GiB | `ok` |
| AutoCAD 컬러 도면 (`Switch-Box`) | AI `P12` (BF16) | 2048 | 1,573 토큰 | **39.3 tok/s** / 40.4초 | 8.15 / 10.10 GiB | `ok` |
| 장비·부품 도면 (`6K` 토큰급) | AI `P12` (BF16) | 2048 | 5,816~6,368 토큰 | **40.2~41.1 tok/s** / 2분 22초~38초 | 8.15 / 10.10 GiB | `ok` |
| AutoCAD 컬러 도면 (`Switch-Box`) | **VTracer `cad_color`** + 크롭/2× | 1154×874 | **483 패스 (9 색상 레이어)** | **0.29초** | **0.00 GiB (CPU)** | `ok` |
| 2D 기계 공학 도면 (`2064×2432`) | **VTracer `cad_bw`** + 크롭/선명화 | 2064×2432 | **455 패스 (`lineart`)** | **0.59초** | **0.00 GiB (CPU)** | `ok` |
| HBM 소켓 실사진 (`Die_carrier`, `600×613`) | **VTracer `ppt_illustration`** (실키 컬러+2단계 외곽선) | 754×1114 | **725 패스 (4 레이어 · 260.6 KB · 글자/핀/실루엣 보존)** | **0.54초** | **0.00 GiB (CPU)** | `ok` |
| HBM 소켓 실사진 (`Die_carrier`, `600×613`) | **하이브리드 AI (`P12` BF16 + `--hybrid-guide`)** | 2048 | **5,730 토큰 (AI 10레이어 클리핑 + 정밀 마킹 40 + 2단계 외곽선)** | **41.36 tok/s** / 155.3초 | 8.15 / 8.81 GiB | `ok` |
| HBM 소켓 실사진 (`Die_carrier`, `600×613`) | **VTracer `ppt_photo`** (기존 5,218 패스/925 KB → 개선) | 754×1114 | **391 패스 (105.4 KB · 글자/핀 보존)** | **0.25초** | **0.00 GiB (CPU)** | `ok` |
| HBM 소켓 실사진 (`Die_carrier`, `600×613`) | **VTracer `ppt_lineart`** (특허/매뉴얼 선화) | 754×1114 | **336 패스 (159.8 KB)** | **0.18초** | **0.00 GiB (CPU)** | `ok` |
| 반도체 테스트 장비 (`T5833`, `480×270`) | **VTracer `ppt_illustration`** (실키 컬러+2단계 외곽선) | 500×532 | **461 패스 (4 레이어 · 110.7 KB)** | **0.33초** | **0.00 GiB (CPU)** | `ok` |
| 반도체 테스트 장비 (`T5833`, `480×270`) | **VTracer `ppt_photo` / `ppt_lineart`** | 500×532 | **200 패스(46.1 KB) / 296 패스(62.9 KB)** | **0.09초 / 0.07초** | **0.00 GiB (CPU)** | `ok` |
| `Die_carrier` AI SVG → **PPT 호환 정리** | `sanitize_svg_for_ppt` (`--ppt-svg`) | 1024×1024 | `<use>` **32→0**, `<pattern>` **3→0**, 배경 제거 | **< 0.01초** | **0.00 GiB (CPU)** | `ok` |

### B. RTX 4050 Laptop (6GB, Ada `sm_89`, PyTorch `2.6.0+cu124`, Transformers `4.46.3`)

- **양자화 정확도 검증**: NF4 `Linear4bit` 정확히 2,112개(초기 `2.89 GiB`), INT8 `Linear8bitLt` 정확히 2,112개(초기 `4.02 GiB`), 비전 타워(`sam_model`, `vision_model`, `projector`) 전부 BF16 유지
- **SAM 청크 Attention 패치 (`chunk=1024`)**: 1024 입력 원본 대비 오차 **`0.0`**(비트 일치), 2048 입력 SAM 피크 증가량 **`0.63 GiB`** (`2.89 → 3.53 GiB`)

| 테스트 유형 | 양자화 | 해상도 | 생성 토큰 | 속도 | Peak Alloc | Peak Reserved | 결과 |
|---|---|---:|---:|---:|---:|---:|---|
| CAD 도면 (`2400×1792`) | NF4 (`P6`) | 2048 | 2,299 | 17.8 tok/s | 3.60 GiB | 4.33 GiB | `ok` (6개 레이어) |
| 막대 차트 (한글 라벨) | NF4 (`P6`) | 2048 | 702 | 10.5 tok/s | 3.60 GiB | 4.33 GiB | `ok` |
| 플로차트 다이어그램 | NF4 (`P6`) | 2048 | 1,109 | 12.0 tok/s | 3.60 GiB | 4.33 GiB | `ok` |
| 투명 배경 RGBA 아이콘 | NF4 (`P6`) | 2048 | 335 | 10.9 tok/s | 3.60 GiB | 4.33 GiB | `ok` |
| 인물 사진 (고디테일) | NF4 (`P6`) | 1024 | 17,547 | 17.3 tok/s (12K까지) | 3.23 GiB | — | `ok` (13개 레이어) |
| INT8 기능 테스트 | INT8 | 1024 | 326 | 5.5 tok/s | 4.20 GiB | 4.34 GiB | `ok` |

---

## 9. 트러블슈팅

| 증상 | 원인 | 해결 방법 |
|---|---|---|
| `torch.cuda.is_available() == False` | CPU 전용 PyTorch 설치됨 | `uv pip show torch`에 `+cu124` 또는 `+cu128` 확인 후 §2 또는 §3 절차대로 재설치 |
| `no kernel image is available` / `sm_120 is not compatible` | RTX 50xx에서 `cu124` PyTorch 사용 | §2-B에 따라 `cu128` PyTorch + `uv pip install -P bitsandbytes bitsandbytes` 적용 후 `.venv\Scripts\python.exe`로 실행 |
| `does not contain metadata` 오류 | safetensors 메타데이터 누락 | `.venv\Scripts\python.exe scripts\fix_safetensors_metadata.py` 실행 |
| 폐쇄망에서 모델 로드 시 오래 멈추거나 연결 오류 | `local_files_only` 미적용 또는 모델 파일 누락 | 최신 코드(`local_files_only=True`, `HF_HUB_OFFLINE=1` 기본 적용) 사용 및 `models/Unlimited-SVG` 전체 파일 반입 여부 확인 |
| 8GB GPU(RTX 3070)에서 속도가 느림 (5~8 tok/s) | 기본 `P8`의 `INT8` 커널 특성 | GUI 양자화 방식에서 **`NF4`**(`--quant nf4`) 선택 시 2~3배 빨라지고 VRAM 1.13 GiB 추가 확보 |
| 10,000+ 토큰 후반에 급격히 느려짐 | Windows Sysmem Fallback | 최신 코드(`ChunkedDynamicCache`) 재시작 + §6.3 NVIDIA 제어판 Sysmem Fallback 비활성화 |
| `repetition_loop` 자동 중단 또는 `invalid_xml` | 실사 사진에 AI `CAD · 도면 (Temp 0.0)` + `얇은 선 선명화` 사용 | GUI 오류 진단 카드에서 **VTracer `PPT 기술 일러스트`** 또는 **AI `사진 · 일러스트 (Temp 0.6)` + `하이브리드 정밀 외곽 보정`**으로 전환 |
| SAM 인코딩 중 OOM | 청크 크기 과다 또는 여유 VRAM 부족 | `--sam-chunk 512`로 축소 및 불필요한 GPU 앱 종료 |
| `UnicodeEncodeError: 'cp949'` | 한국어 Windows 콘솔 인코딩 | `run_gui.bat` 사용 또는 `.venv\Scripts\python.exe -X utf8 ...`로 실행 |
| `Torch was not compiled with flash attention` 경고 | Windows PyTorch 빌드 특성 | 정상 동작(Memory-Efficient SDPA 사용)이므로 무시 가능 |

---

## 10. 개발 및 테스트

```powershell
# 전체 단위 · 전처리 · VTracer · ChunkedDynamicCache · 레이어 · GUI API 테스트 실행
.venv\Scripts\python.exe -m pytest -v
```

- 상세 아키텍처 및 포팅 설계 문서는 [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)를 참고하세요.
- 원본 모델 및 라이선스(MIT): [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG)
- 정밀 트레이싱 엔진: [visioncortex/vtracer](https://github.com/visioncortex/vtracer)
