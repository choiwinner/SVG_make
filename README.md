# Unlimited-SVG Studio (Windows Native GPU)

[Baidu Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) (`baidu/Unlimited-SVG`) 모델을 **WSL2나 Docker 없이 Windows 환경의 NVIDIA RTX 30 / 40 / 50 시리즈 GPU**에서 바로 실행할 수 있도록 구성한 로컬 추론 CLI 및 웹 스튜디오 GUI입니다.

6GB VRAM 노트북(RTX 4050)부터 24~32GB 하이엔드 GPU(RTX 3090 / 4090 / 5090)까지 **실제 GPU VRAM을 자동 감지**하여 양자화·비전 오프로드·SAM 청크 크기를 자동 최적화합니다.

---

## 주요 기능

- **Windows 네이티브 실행**: `uv` + Python 3.12 가상환경(`.venv`), `run_gui.bat` 더블클릭 원클릭 실행
- **메모리 자동 최적화 (6GB VRAM 구동 가능)**
  - **SAM 청크 Attention 런타임 패치**: 2048×2048 입력 시 발생하는 ~6.4GB 상대위치 bias OOM을 원본 대비 오차 `0.0`(비트 일치)으로 `0.63 GiB`까지 절감
  - **MoE Expert 선택 양자화**: 비전 인코더(SAM+CLIP)와 `lm_head`·어텐션은 BF16으로 보존하고 2,112개 routed experts만 NF4/INT8 양자화
  - **비전 타워 CPU 오프로드**: 이미지 인코딩 직후 비전 모듈을 CPU로 내려 긴 SVG 디코딩용 KV 캐시 공간 확보
- **웹 스튜디오 GUI (`Unlimited-SVG Studio`)**
  - 드래그 앤 드롭, 클릭 업로드, **`Ctrl+V` 클립보드 붙여넣기**, `samples/` 원클릭 로드
  - **4종 뷰어 & 동기화 줌/팬**: 슬라이더 겹쳐보기(Before/After), 나란히 비교, SVG 단독 보기, SVG 소스 코드
  - **SVG 레이어 인스펙터**: 생성된 시맨틱 레이어(`<g id="...">`)별 표시/숨김 실시간 토글, 단독 보기(`S`), 레이어별 개별 `.svg` 다운로드, 선택 조합 `.svg` 저장, 전체/선택 레이어 **일괄 `.zip` 내보내기**, 로컬 `outputs/.../layers/` 분리 저장
  - **실시간 SSE 진행률 & 중단**: 생성 토큰 수, `tok/s`, 경과 시간, 라이브 코드 프리뷰, 안전한 즉시 중단(부분 결과 보존)

---

## 1. 시스템 요구 사항

| 항목 | 최소 / 권장 사양 |
|---|---|
| **OS** | Windows 10 / 11 (64-bit) |
| **GPU** | NVIDIA GeForce **RTX 30xx / 40xx / 50xx** (BF16 지원, VRAM 6GB 이상) |
| **시스템 RAM** | **16GB 이상** 권장 (모델 로드, 메타데이터 보정, 비전 CPU 오프로드) |
| **디스크 여유 공간** | **15GB 이상** (모델 ~6.7GB + `.venv` ~4GB, 메타데이터 보정 시 임시 ~7GB 추가) |
| **패키지 도구** | [`uv`](https://docs.astral.sh/uv/) (`winget install astral-sh.uv`로 설치 가능) |

---

## 2. GPU 시리즈별 설치 가이드 (RTX 30xx / 40xx / 50xx)

> **중요**: Windows에서 일반 PyPI의 `torch`는 **CPU 전용 빌드**입니다. 반드시 GPU 아키텍처에 맞는 CUDA 휠을 사용해야 합니다.

### 공통 사전 준비
```powershell
git clone <이 저장소 URL>
cd SVG_make
```

### A. RTX 30xx (Ampere, `sm_86`) 및 RTX 40xx (Ada Lovelace, `sm_89`)
- **필요 드라이버**: NVIDIA 드라이버 **551.61 이상** (CUDA 12.4 호환)
- 기본 `pyproject.toml`이 CUDA 12.4(`torch==2.6.0+cu124`)로 설정되어 있어 한 줄로 끝납니다.

```powershell
# 1. 가상환경(.venv) 생성 및 CUDA 12.4 PyTorch + 전체 의존성 설치
uv sync --python 3.12

# 2. GPU · CUDA · BF16 · bitsandbytes 4bit 동작 확인
.venv\Scripts\python.exe scripts\check_env.py
```

### B. RTX 50xx (Blackwell, `sm_120` — RTX 5060 / 5070 / 5080 / 5090 등)
- **필요 드라이버**: NVIDIA 드라이버 **572.x 이상** (CUDA 12.8+ 지원)
- **주의**: PyTorch 2.6 `cu124` 빌드에는 Blackwell(`sm_120`) 커널이 없어 `no kernel image is available for execution on the device` 오류가 발생합니다. 반드시 **CUDA 12.8 (`cu128`)** 빌드의 PyTorch와 최신 `bitsandbytes`로 교체해야 합니다.

```powershell
# 1. 기본 의존성 설치 (transformers==4.46.3 등)
uv sync --python 3.12

# 2. PyTorch / torchvision을 Blackwell(sm_120) 지원 cu128 빌드로 교체
uv pip install --python .venv --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. cu128 바이너리가 포함된 최신 bitsandbytes 확인/업그레이드
uv pip install --python .venv --upgrade bitsandbytes

# 4. sm_120 인식 및 환경 진단
.venv\Scripts\python.exe scripts\check_env.py
```

> **RTX 50xx 실행 시 주의**: `uv run ...`을 그냥 실행하면 `uv.lock`의 `cu124` 버전으로 자동 동기화(다운그레이드)될 수 있습니다. RTX 50xx에서는 반드시 **`run_gui.bat`**, **`.venv\Scripts\python.exe ...`**, 또는 **`uv run --no-sync ...`**로 실행하세요.

---

## 3. 모델 다운로드 및 메타데이터 보정

모델 가중치(`baidu/Unlimited-SVG`, 약 6.7GB)는 용량 문제로 Git에 포함되지 않으므로 최초 1회 로컬에 다운로드해야 합니다.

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

### 수동 다운로드 (네트워크 환경에 따라)
- 다운로드가 자주 끊길 경우 최대 재시도 횟수를 늘릴 수 있습니다:
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\download_model.ps1 -MaxRetries 30
  ```
- 또는 [Hugging Face](https://huggingface.co/baidu/Unlimited-SVG) / [ModelScope](https://modelscope.cn/models/baidu/Unlimited-SVG)에서 전체 파일을 받아 `models/Unlimited-SVG/` 폴더에 넣은 뒤 `fix_safetensors_metadata.py`만 실행하면 됩니다.

---

## 4. 사용 방법

### 4.1 GUI 스튜디오 (추천)

1. 프로젝트 루트의 **`run_gui.bat`** 파일을 더블클릭합니다.
   - 또는 터미널에서 `.venv\Scripts\python.exe -m svg_make.gui.server` 실행
2. 브라우저에서 http://127.0.0.1:7860 이 자동으로 열립니다.
3. 좌측 패널에서 이미지를 드래그·클릭·`Ctrl+V`로 불러온 뒤 프리셋과 해상도를 선택하고 **SVG로 변환하기**를 누릅니다.
4. 변환 완료 후:
   - 상단 탭에서 **슬라이더 비교 / 나란히 보기 / SVG 단독 / SVG 코드** 전환 (마우스 휠 확대·드래그 이동)
   - 우측 **SVG 레이어** 패널에서 레이어별 표시 토글, 단독 보기(`S`), 개별 `.svg` 다운로드, 선택 조합 `.svg` 저장, 전체/선택 **`.zip` 일괄 내보내기**, `outputs/.../layers/` 로컬 분리 저장

### 4.2 CLI 실행

```powershell
# 실행 전 현재 GPU 프로파일과 예상 VRAM 확인 (모델 로드 없음)
.venv\Scripts\python.exe -m svg_make samples\cad_ex.png --dry-run

# CAD / 도면 변환 (2048px, temperature=0.0, 레이어별 개별 SVG 자동 분리)
.venv\Scripts\python.exe -m svg_make samples\cad_ex.png --preset cad --split-layers

# 사진 / 일러스트 변환 (반복 루프 방지를 위한 temperature=0.6)
.venv\Scripts\python.exe -m svg_make photo.jpg --preset photo

# 폴더 내 이미지 일괄 변환 (모델 1회 로드 후 연속 처리)
.venv\Scripts\python.exe -m svg_make samples --out outputs
```

#### 주요 CLI 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--out` | `outputs` | 결과 저장 루트 폴더 |
| `--model-dir` | `models/Unlimited-SVG` | 로컬 모델 폴더 경로 |
| `--profile` | `auto` | 프로파일 수동 지정 (`auto`, `P6`, `P8`, `P10`, `P12`) |
| `--quant` | 프로파일 기본값 | 양자화 강제 지정 (`nf4`, `int8`, `bf16`) |
| `--sam-chunk` | 프로파일 기본값 | SAM global attention 쿼리 청크 행 수 (`512`, `1024`, `2048`, `4096`) |
| `--max-new-tokens` | `30000` | 최대 생성 토큰 수 |
| `--no-offload-vision` | 비활성화 | 비전 타워 CPU 오프로드 비활성화 |
| `--resolution` | `2048` | 입력 해상도 (`2048` 권장 / `1024` 테스트용) |
| `--preset` | `cad` | temperature 프리셋 (`cad`/`chart`/`diagram`=0.0, `photo`=0.6) |
| `--temperature` | 프리셋 따름 | 샘플링 temperature 직접 지정 |
| `--split-layers` | 비활성화 | 최상위 `<g id="...">` 레이어를 `outputs/<stem>/layers/`에 개별 SVG로 저장 |
| `--dry-run` | 비활성화 | 모델 로드 없이 GPU 프로파일 및 예상 VRAM만 출력 |

#### 출력 폴더 구조 (`outputs/<이름>/`)
- `input.png`: EXIF 회전 보정·투명 배경 흰색 합성·정사각 패딩 적용 입력 이미지
- `raw.txt`: 실시간 스트리밍 원시 출력 (중단/OOM 시에도 부분 결과 보존)
- `output.svg`: `<svg>...</svg>` 추출 및 XML 구문 검증을 통과한 최종 벡터 파일
- `compare.html`: `input.png`와 `output.svg`를 브라우저에서 나란히 비교하는 정적 HTML
- `run.json`: 프로파일, 토큰 수, 소요 시간, `tok/s`, 피크 VRAM 등 실행 메타데이터
- `layers/`: 레이어 분리 저장 시 `01_<레이어ID>.svg`, ..., `layers.json` 생성

---

## 5. GPU 시리즈 · VRAM별 최적화 가이드

이 도구는 GPU 제품명이 아니라 **실제 총 VRAM과 현재 여유 VRAM**을 감지하여 4개 프로파일 중 하나를 자동 선택합니다.

### 5.1 자동 VRAM 프로파일 표

| 프로파일 | 총 VRAM 기준 | 양자화 (MoE Experts) | 비전 오프로드 | SAM 청크 | 예상 피크 (Prefill / Decode 30K) |
|---|---|---|---|---:|---|
| **P6** | < 7.0 GiB | NF4 (4bit) | 사용 | 1024 | ~4.30 / ~4.86 GiB |
| **P8** | 7.0 ~ 9.5 GiB | INT8 (8bit) | 사용 | 2048 | ~5.81 / ~5.99 GiB |
| **P10** | 9.5 ~ 11.5 GiB | BF16 (무손실) | 사용 | 2048 | ~8.00 / ~8.18 GiB |
| **P12** | ≥ 11.5 GiB | BF16 (무손실) | 미사용 | 4096 | ~8.75 / ~8.93 GiB |

### 5.2 RTX 30 / 40 / 50 대표 모델별 권장 세팅

| GPU 모델 | VRAM | 자동 프로파일 | 추천 최적화 세팅 및 팁 |
|---|---:|---|---|
| **RTX 4050 Laptop** | 6GB | `P6` (NF4) | 기본 `P6` 그대로 사용. 여유 VRAM 확보를 위해 브라우저/게임 종료 권장. 12K+ 장문 생성 시 `PYTORCH_CUDA_ALLOC_CONF` 자동 적용 |
| **RTX 3060 Ti / 3070 / 3070 Ti**<br>**RTX 4060 / 4060 Ti 8GB / 4070 Laptop**<br>**RTX 5060 / 5060 Laptop** | 8GB | `P8` (INT8) | 정확도 우선은 기본 `P8`(INT8). **생성 속도를 약 2배 빠르게** 하려면 `--quant nf4` (GUI 고급 설정에서 `NF4`) 선택 권장 |
| **RTX 3080 10GB** | 10GB | `P10` (BF16) | 무손실 BF16 + 비전 오프로드. 모니터/웹 브라우저가 VRAM을 1.2GB 이상 점유해 여유가 8.8 GiB 미만이면 자동으로 `P8`로 안전 하향됨 |
| **RTX 3060 12GB / 3080 12GB / 3080 Ti**<br>**RTX 4070 / 4070 Super / 4070 Ti**<br>**RTX 5070 12GB** | 12GB | `P12` (BF16) | 무손실 BF16 최고 품질, 비전 오프로드 없이 연속 변환 고속 처리 |
| **RTX 3090 / 4060 Ti 16GB / 4080 / 4090**<br>**RTX 5070 Ti / 5080 / 5090** | 16~32GB | `P12` (BF16) | 무손실 BF16 최고 품질. 16GB 이상에서는 `--sam-chunk 4096` 기본값으로 여유롭게 구동 |

### 5.3 필수 성능 최적화 체크리스트

1. **Windows NVIDIA 드라이버 Sysmem Fallback 비활성화 (강력 권장)**
   - Windows NVIDIA 드라이버는 VRAM이 부족하면 OOM 오류 대신 시스템 RAM으로 메모리를 스왑하여 **속도가 10배 이상 느려집니다**.
   - **NVIDIA 제어판** → **3D 설정 관리** → **프로그램 설정** → `.venv\Scripts\python.exe` 추가 → **CUDA - 시스템 메모리 대체 정책**을 **`시스템 메모리 대체 사용 안 함(Prefer No Sysmem Fallback)`**으로 변경하세요.
2. **CUDA 메모리 단편화 방지 (자동 적용됨)**
   - 10,000토큰 이상의 복잡한 인물·사진 SVG 생성 시 `DynamicCache` 재할당으로 예약 VRAM이 폭증하는 것을 막기 위해 `run_gui.bat`와 GUI 서버에 아래 환경변수가 기본 적용되어 있습니다:
     ```powershell
     set PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128
     ```
   - *(참고: `expandable_segments:True`는 Windows에서 미지원이므로 사용하지 않습니다.)*
3. **노트북 GPU 전력 제한 해제**
   - 전원 어댑터를 연결하고 Windows 전원 모드를 **최고 성능**으로 설정하세요. 배터리 모드에서는 RTX 4050 등 노트북 GPU가 28W 부근으로 제한되어 속도가 크게 떨어집니다.
4. **8GB GPU에서 속도 vs 정밀도 선택**
   - `bitsandbytes` INT8(LLM.int8)은 커널 특성상 NF4보다 약 2배 느립니다(4050 기준 INT8 `5.5 tok/s` vs NF4 `10.5~17.8 tok/s`). 8GB GPU에서 빠른 반복 작업이 필요하면 `NF4`를, 치수/텍스트 정밀도가 최우선이면 `INT8`을 선택하세요.

---

## 6. 주의 사항

- **`transformers==4.46.3` 버전을 임의로 올리지 마세요**: 모델의 `trust_remote_code` 원격 코드가 4.46 시점의 캐시·어텐션 API(`DynamicCache.from_legacy_cache`, `_prepare_4d_causal_attention_mask`)에 의존합니다.
- **이미지 유형에 맞는 프리셋 선택**:
  - **CAD 도면·차트·다이어그램**: `temperature = 0.0` (`--preset cad` / `chart`). 0.0이 선 좌표와 치수 숫자를 가장 정확히 보존합니다.
  - **사진·인물·자연 풍경**: `temperature = 0.5~0.8` (`--preset photo`, 기본 `0.6`). 0.0으로 사진을 돌리면 동일한 패스가 무한 반복되는 루프에 빠질 수 있습니다.
- **복잡한 사진의 생성 시간과 토큰 수**:
  - CAD·차트는 보통 **700 ~ 2,500 토큰(1~2분)** 만에 끝나지만, 머리카락·피부 음영·레이스 등이 많은 인물·자연 사진은 **10,000 ~ 20,000+ 토큰**을 생성하는 것이 정상입니다.
  - GUI 진행 배너의 라이브 코드 미리보기에서 `M숫자 숫자` 좌표가 계속 변하면 정상 진행 중이며, **똑같은 좌표 줄이 5회 이상 반복될 때만** 무한루프이므로 `변환 중단`을 누르세요.
- **해상도 선택 (`2048px` vs `1024px`)**:
  - 원본 모델은 `2048×2048` 단일 전역 뷰로 학습되었습니다. 1024px는 초기 비전 인코딩 시간만 2~3초 단축할 뿐 디코딩 속도는 거의 같고 작은 글씨 인식률은 떨어지므로, **실사용은 항상 `2048px`를 권장**합니다.
- **Git 업로드 시 주의**:
  - `.gitignore`에 `models/`, `outputs/`, `.venv/`, `*.safetensors`, `samples/*`가 차단되어 있어 대용량 모델과 개인 테스트 이미지가 실수로 올라가지 않습니다.

---

## 7. 실측 검증 결과 (RTX 4050 Laptop 6GB)

테스트 환경: Windows 11, RTX 4050 Laptop GPU (6.00 GiB, sm_89), Python 3.12.9, PyTorch 2.6.0+cu124, Transformers 4.46.3, bitsandbytes 0.50.2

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

## 8. 트러블슈팅

| 증상 | 원인 | 해결 방법 |
|---|---|---|
| `torch.cuda.is_available() == False` | CPU 전용 PyTorch 설치됨 | `uv pip show torch`에 `+cu124` 또는 `+cu128`이 있는지 확인 후 §2 절차대로 재설치 |
| `no kernel image is available` / `sm_120 is not compatible` | RTX 50xx에서 `cu124` PyTorch 사용 | §2-B에 따라 `cu128` PyTorch + 최신 `bitsandbytes`로 교체하고 `.venv\Scripts\python.exe`로 실행 |
| `does not contain metadata` 오류 | safetensors 메타데이터 누락 | `.venv\Scripts\python.exe scripts\fix_safetensors_metadata.py` 실행 |
| `.to is not supported for 4-bit` | bnb 모델 최상위 `.cuda()` 호출 | 내장 `svg_make.loader.load_model()` 사용 (`device_map={"": 0}` 자동 적용) |
| SAM 인코딩 중 OOM | 청크 크기 과다 또는 여유 VRAM 부족 | `--sam-chunk 512`로 축소 및 불필요한 GPU 앱 종료 |
| 10,000+ 토큰 후반에 급격히 느려짐 | KV 캐시 단편화 + Windows Sysmem Fallback | §5.3의 Sysmem Fallback 비활성화 + `PYTORCH_CUDA_ALLOC_CONF` 확인 |
| `UnicodeEncodeError: 'cp949'` | 한국어 Windows 콘솔 인코딩 | `set PYTHONUTF8=1` 설정 후 실행 (`run_gui.bat`에는 자동 포함) |
| `Torch was not compiled with flash attention` 경고 | Windows PyTorch 빌드 특성 | 정상 동작(Memory-Efficient SDPA 사용)이므로 무시 가능 |

---

## 9. 개발 및 테스트

```powershell
# 전체 단위 · 레이어 · GUI API 테스트 실행
.venv\Scripts\python.exe -m pytest -v
```

- 상세 아키텍처 및 포팅 설계 문서는 [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)를 참고하세요.
- 원본 모델 및 라이선스(MIT): [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG)
