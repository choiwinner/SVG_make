# 구현 계획서: Unlimited-SVG를 Windows 네이티브 환경에서 구동 (RTX 4050 6GB / RTX 3070 / RTX 3080)

> **이 문서의 독자**: 이 계획을 실제로 구현할 AI 에이전트
> **목표**: `baidu/Unlimited-SVG`(이미지 → SVG 변환, DeepSeek-OCR 기반 MoE 모델)를 **WSL/Docker 없이 Windows에서 바로** 실행하는 CLI를 만든다. GPU의 VRAM 크기를 감지해 메모리 프로파일을 자동으로 고른다.
> **작업 루트**: `c:\python\SVG_make` (원본 저장소는 `c:\python\SVG_make\Unlimited-SVG`에 이미 클론되어 있음, **수정 금지**)

---

## 0. 반드시 지킬 규칙

1. 문서, 코드 주석, 로그 메시지는 **모두 한국어**로 작성한다.
2. 가상환경은 **uv**로 만들고 경로는 **`.venv`**로 한다. 시스템 Python은 3.14지만 **Python 3.12를 고정**한다 (torch 2.6이 3.14를 지원하지 않음).
3. 원본 클론(`Unlimited-SVG/`)과 HF 원격 코드 파일(`models/Unlimited-SVG/*.py`)은 **수정하지 않는다**. 필요한 변경은 모두 **런타임 몽키패치**(`svg_make/patches.py`)로 처리한다.
4. `transformers==4.46.3`은 **반드시 고정**한다. 원격 코드가 `DynamicCache.from_legacy_cache`, `_prepare_4d_causal_attention_mask`, `LlamaAttention` 같은 4.46 시점의 API에 의존한다.
5. 시각화가 필요하면 matplotlib + koreanize-matplotlib를 쓰고 seaborn 스타일은 쓰지 않는다. Streamlit은 이번 범위가 아니며, 만들게 되면 plotly만 쓴다.
6. 각 Phase의 **완료 기준**을 통과해야 다음 Phase로 넘어간다. 실패하면 §9 트러블슈팅을 먼저 확인한다.

---

## 1. 배경 지식 (사전 분석 결과)

### 1.1 모델 구성 (HF `config.json`, 원격 코드 기준)

| 구성 | 사양 | 파라미터 | BF16 크기 |
|---|---|---|---|
| 디코더 | DeepSeek-V2 MoE, 12층, hidden 1280, MHA 10헤드(헤드 차원 128, MLA 미사용), 0층은 dense, 1~11층은 MoE(routed 64개 중 top-6 + 공유 2개, expert FFN 896), vocab 129,280, 최대 길이 32,768 | | |
| └ routed experts | 11층 × 64개 × 3개 Linear(1280↔896) = **2,112개 Linear** | ~2.42B | 4.84GB |
| └ 임베딩 + lm_head | | ~0.33B | 0.66GB |
| └ attention + dense FFN + 공유 expert | | ~0.18B | 0.36GB |
| 비전 | SAM ViT-B(12층, window 14, global 2·5·8·11층) + CLIP-L(24층) + linear projector | ~0.40B | 0.80GB |
| **합계** | 단일 shard `model-00001-of-000001.safetensors` | ~3.33B | **6.67GB** |

### 1.2 메모리 계산식 (프로파일 설계 근거, 단위 GB)

- CUDA 컨텍스트 + cuBLAS 작업공간: 약 **0.4**
- KV 캐시: 2 × 12층 × 1280 × 2byte = **토큰당 약 61KB**. 1K 토큰이면 0.061GB, **30K 토큰이면 약 1.84GB**
- 비전 토큰: 2048 해상도에서 (32+1)×32+1 = **1,057개**
- **SAM global attention 문제**: 원본 [`deepencoder.py`의 `Attention.forward`](file:///c:/python/SVG_make/docs/reference_hf/deepencoder.py#L819-L847)가 상대위치 bias를 `(B, 12, L, L)` 크기로 한 번에 만든다. 2048 입력이면 L = 128² = 16,384이므로 **12×16384²×2byte ≈ 6.4GB**다. 그대로 두면 6/8/10GB GPU 모두 OOM이 난다. 쿼리를 청크로 나누면 청크 c행당 bias가 `12 × c × 16384 × 2byte`로 줄어든다 (c=1024이면 0.4GB, 2048이면 0.8GB, 4096이면 1.6GB).
- 디코딩 중 작업 메모리: 약 0.3

### 1.3 Windows 고유 이슈 (사전 확인됨)

| 이슈 | 대응 |
|---|---|
| PyPI의 torch Windows 휠은 **CPU 전용** | uv 인덱스를 `https://download.pytorch.org/whl/cu124`로 고정 |
| vLLM은 Windows 미지원 | Transformers 경로만 사용 |
| flash-attn / Triton 없음 | 원격 코드가 `is_flash_attn_2_available()`로 자동 우회. `attn_implementation="eager"` 사용. `build_sam_fast_vit_b`(torch.compile)는 실제 경로에서 호출되지 않음 |
| 한국어 콘솔 cp949 | `PYTHONUTF8=1`. 원본의 `NoEOSTextStreamer`(콘솔 print)는 쓰지 않고, 직접 만든 UTF-8 파일 스트리머를 쓴다 |
| **NVIDIA 드라이버의 Sysmem Fallback** | Windows 드라이버는 VRAM이 부족하면 OOM을 내지 않고 시스템 RAM으로 넘쳐서 **극단적으로 느려진다**. 검증할 때는 NVIDIA 제어판 → 3D 설정 관리 → 프로그램 설정 → `.venv\Scripts\python.exe` → **"CUDA - 시스템 메모리 대체 정책: 시스템 메모리 대체 사용 안 함(Prefer No Sysmem Fallback)"**으로 설정하도록 문서화한다 (사용자가 직접 수행). 코드에서는 실행 후 `peak / total` 비율을 경고로 출력한다 |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments` | Windows 미지원이므로 **설정하지 않는다** |
| HF 캐시 symlink 경고 | `hf download --local-dir models/Unlimited-SVG`로 로컬 폴더에 직접 받는다 |

---

## 2. GPU 프로파일 설계 (핵심)

`torch.cuda.get_device_properties(0).total_memory`를 기준으로 고른다. 제품명으로 고르지 않는다. 노트북용 3070·3080은 VRAM 용량이 데스크톱과 다르다.

| 프로파일 | 총 VRAM 범위 | 대상 예시 | 양자화 | 비전 오프로드 | SAM 청크 | max_new_tokens 기본값 |
|---|---|---|---|---|---|---|
| **P6** | < 7.0GB | **RTX 4050 Laptop 6GB** (지금 개발 환경) | **NF4**, routed experts만 | ✅ | 1024 | 30000 |
| **P8** | 7.0 ~ 9.5GB | **RTX 3070 8GB** (데스크톱/노트북), RTX 3080 Laptop 8GB | **INT8**, routed experts만 (NF4로 바꿀 수 있음) | ✅ | 2048 | 30000 |
| **P10** | 9.5 ~ 11.5GB | **RTX 3080 10GB** (데스크톱) | **없음 (BF16)** | ✅ | 2048 | 30000 |
| **P12** | ≥ 11.5GB | **RTX 3080 12GB**, RTX 3080 Laptop 16GB | 없음 (BF16) | ❌ | 4096 | 30000 |

### 2.1 프로파일별 예상 피크 메모리 (GB, 컨텍스트 0.4 포함)

| 프로파일 | Prefill (비전 실행) | Decode (KV 30K) | 사용 가능 VRAM (추정) | 여유 |
|---|---|---|---|---|
| P6 (NF4) | 0.4 + 1.02 + 1.30 + 0.80 + 0.8 ≈ **4.3** | 0.4 + 2.32 + 1.84 + 0.3 ≈ **4.9** | ~5.5 | 약 0.6 |
| P8 (INT8) | 0.4 + 3.44 + 0.80 + 1.2 ≈ **5.8** | 0.4 + 3.44 + 1.84 + 0.3 ≈ **6.0** | ~7.2 | 약 1.2 |
| P10 (BF16) | 0.4 + 6.67 + 1.2 ≈ **8.3** | 0.4 + 5.87 + 1.84 + 0.3 ≈ **8.4** | ~9.0 (모니터 연결 시 감소) | **약 0.6 (빠듯함)** |
| P12 (BF16) | 0.4 + 6.67 + 2.4 ≈ **9.5** | 0.4 + 6.67 + 1.84 + 0.3 ≈ **9.2** | ~11.2 | 약 1.7 |

> [!IMPORTANT]
> - **P10 (RTX 3080 10GB)**는 데스크톱 모니터·브라우저가 VRAM을 1GB 넘게 쓰면 부족해진다. 그래서 CLI는 시작할 때 `torch.cuda.mem_get_info()`의 **free 메모리**까지 확인한다. `free < 8.8GB`이면 자동으로 P8(INT8)로 한 단계 내리고 그 사실을 경고로 출력한다.
> - Ampere(30 시리즈, sm_86)와 Ada(4050, sm_89) 모두 BF16과 bitsandbytes를 지원한다. FP8은 쓰지 않으므로 아키텍처 차이로 인한 분기는 필요 없다.
> - 개발 머신(4050)에서 직접 검증할 수 있는 것은 **P6 전체**와 **INT8 경로 기능 테스트**(1024 해상도, 짧은 출력)뿐이다. **P10/P12의 BF16 경로는 실제 3080 장비에서 확인할 체크리스트**로 남긴다 (Phase 6).

---

## 3. 최종 디렉터리 구조

```
c:\python\SVG_make\
├─ pyproject.toml              # uv 프로젝트 (Python 3.12, torch cu124 인덱스)
├─ .gitignore                  # .venv/, models/, outputs/, Unlimited-SVG/, __pycache__/
├─ README_windows.md           # 설치·실행·프로파일·트러블슈팅 (한국어)
├─ Unlimited-SVG\              # 원본 클론 (수정 금지, 참고용)
├─ models\Unlimited-SVG\       # HF 가중치 + 원격 코드 (Phase 1에서 다운로드)
├─ svg_make\
│  ├─ __init__.py
│  ├─ profiles.py              # VRAM → 프로파일 선택 (GPU 없이 테스트 가능한 순수 로직)
│  ├─ loader.py                # 토크나이저/모델 로드, 양자화 설정
│  ├─ patches.py               # SAM 청크 attention, 비전 오프로드 훅
│  ├─ generation.py            # generate 래퍼, UTF-8 파일 스트리머
│  ├─ preprocess.py            # 알파 처리, EXIF 회전, 2048 패딩
│  ├─ postprocess.py           # SVG 추출·검증, compare.html 생성
│  └─ cli.py                   # 진입점 (단일 파일/폴더 일괄 처리)
├─ scripts\
│  ├─ check_env.py             # GPU/CUDA/bnb 진단 + 추천 프로파일 출력
│  ├─ download_model.ps1
│  ├─ fix_safetensors_metadata.py   # 조건부 사용 (Phase 1)
│  ├─ make_test_images.py      # 합성 테스트 이미지 (차트/다이어그램/아이콘+텍스트)
│  ├─ verify_sam_patch.py      # 원본과 패치의 수치 동일성 검증
│  └─ bench.py                 # 프로파일별 메모리·속도 측정 → outputs/bench.csv
├─ tests\
│  ├─ test_profiles.py
│  └─ test_postprocess.py
├─ samples\                    # 테스트 입력
└─ outputs\                    # 결과 (이미지마다 하위 폴더)
```

---

## 4. Phase별 작업

### Phase 0 — 환경 구축

**작업**
1. `.gitignore`를 만든다.
2. `pyproject.toml`을 아래 내용으로 만든다.

```toml
[project]
name = "svg-make"
version = "0.1.0"
requires-python = ">=3.12,<3.13"
dependencies = [
  "torch==2.6.0",
  "torchvision==0.21.0",
  "transformers==4.46.3",
  "tokenizers==0.20.3",
  "safetensors",
  "accelerate",          # README 기준 1.16.0. 충돌하면 torch 2.6과 호환되는 버전으로 완화
  "bitsandbytes>=0.45",  # Windows CUDA 공식 휠 지원 버전
  "einops",
  "addict",
  "easydict",
  "pillow",
  "requests",
  "huggingface_hub[cli]",
  "tqdm",
  "numpy",
]

[project.scripts]
svg-make = "svg_make.cli:main"

[dependency-groups]
dev = ["pytest"]

[tool.uv.sources]
torch = [{ index = "pytorch-cu124" }]
torchvision = [{ index = "pytorch-cu124" }]

[[tool.uv.index]]
name = "pytorch-cu124"
url = "https://download.pytorch.org/whl/cu124"
explicit = true

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["svg_make"]
```

3. `uv python install 3.12` → `uv sync`. 결과로 `.venv`가 생겨야 한다.
4. `scripts/check_env.py`를 만든다. 출력 항목:
   - torch 버전, `torch.version.cuda`, `torch.cuda.is_available()`
   - GPU 이름, compute capability, `is_bf16_supported()`
   - total/free VRAM (`mem_get_info`)
   - bitsandbytes import 결과 + 4bit Linear 순전파 1회 (`bnb.nn.Linear4bit(1280, 896)`을 cuda로 올려 실행)
   - `profiles.select_profile()`이 고른 추천 프로파일
   - Sysmem Fallback 설정 안내문

**완료 기준**
- `uv run python scripts/check_env.py`에서 `cuda=True`, `capability=(8, 9)`, `bf16=True`, bnb 4bit 순전파 성공, `추천 프로파일=P6`이 나온다.
- 문제가 생기면: accelerate·pillow 버전 충돌은 해당 패키지의 버전을 완화한다. bnb가 CUDA를 찾지 못하면 `uv run python -m bitsandbytes` 진단 결과를 기록한다.

---

### Phase 1 — 모델 다운로드 및 shard 메타데이터 확인

**작업**
1. `scripts/download_model.ps1`:
   ```powershell
   $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
   uv run hf download baidu/Unlimited-SVG --local-dir models/Unlimited-SVG
   ```
   (약 6.7GB를 받으며 네트워크가 필요하다. 실패하면 재시도한다. `hf` 명령이 없으면 `huggingface-cli download`를 쓴다.)
2. shard 메타데이터를 확인한다:
   ```python
   from safetensors import safe_open
   with safe_open("models/Unlimited-SVG/model-00001-of-000001.safetensors", "pt") as f:
       print(f.metadata())
   ```
3. **결과가 `None`인 경우에만** `scripts/fix_safetensors_metadata.py`를 실행한다. 원본 `infer_hf.py`의 L30-36 분기가 바로 이 상황을 처리하기 위한 것이다. 메타데이터가 없으면 transformers 4.46의 safetensors 로드가 실패하고, `state_dict`를 직접 넘기는 방식은 양자화 로드와 충돌할 수 있다.
   - 원본을 `.orig`로 백업 → `load_file`로 읽기 → `save_file(tensors, path, metadata={"format": "pt"})`로 다시 저장
   - 피크 RAM이 약 7GB, 추가 디스크가 약 7GB 필요하다는 점을 스크립트 시작 시 안내한다.

**완료 기준**: `models/Unlimited-SVG/`에 `config.json`, `modeling_unlimitedsvg.py`, `modeling_deepseekv2.py`, `deepencoder.py`, `conversation.py`, `configuration_deepseek_v2.py`, 토크나이저 파일, shard가 있고, `metadata()`가 `{"format": "pt"}`를 포함한다.

---

### Phase 2 — `profiles.py` + `loader.py`

**`profiles.py` (GPU 의존성 없음)**
```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Profile:
    name: str            # "P6" | "P8" | "P10" | "P12"
    quant: str           # "nf4" | "int8" | "bf16"
    offload_vision: bool
    sam_chunk: int
    max_new_tokens: int = 30000

PROFILES = {
    "P6":  Profile("P6",  "nf4",  True,  1024),
    "P8":  Profile("P8",  "int8", True,  2048),
    "P10": Profile("P10", "bf16", True,  2048),
    "P12": Profile("P12", "bf16", False, 4096),
}

def select_profile(total_gb: float, free_gb: float | None = None) -> tuple[Profile, list[str]]:
    """총 VRAM으로 프로파일을 고르고, free VRAM이 부족하면 한 단계 낮춘다. (프로파일, 경고 목록)을 반환."""
    # 기준: <7.0 → P6, <9.5 → P8, <11.5 → P10, 그 이상 → P12
    # free 하한: P12는 10.5, P10은 8.8, P8은 6.6, P6은 5.0 (미달하면 한 단계 낮추고 경고 추가, P6 미달이면 경고만)
```
CLI 옵션 `--quant`, `--sam-chunk`, `--max-new-tokens`, `--no-offload-vision`으로 프로파일 값을 덮어쓸 수 있게 한다 (`dataclasses.replace` 사용).

**`loader.py`**
```python
import torch
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

# routed experts만 양자화하려면 아래 모듈을 제외한다 (부분 문자열 매칭 규칙은 아래 주의사항 참고)
SKIP_EXPERTS_ONLY = ["sam_model", "vision_model", "projector", "lm_head",
                     "self_attn", "shared_experts", "layers.0.mlp"]
SKIP_ALL_LM = ["sam_model", "vision_model", "projector", "lm_head"]   # 대체안

def load(model_dir: str, quant: str, skip=SKIP_EXPERTS_ONLY):
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    kw = dict(trust_remote_code=True, use_safetensors=True, torch_dtype=torch.bfloat16,
              attn_implementation="eager", low_cpu_mem_usage=True, device_map={"": 0})
    if quant == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=skip)
    elif quant == "int8":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
    model = AutoModel.from_pretrained(model_dir, **kw).eval()
    # 주의: 원본처럼 .cuda()를 호출하지 않는다 (bnb 모델은 .to/.cuda 불가). device_map으로 이미 GPU에 올라가 있다.
    return tok, model
```

**주의사항**
- **`"gate"`를 skip 목록에 넣으면 안 된다.** 부분 문자열 매칭 때문에 expert의 `gate_proj`까지 제외된다. `MoEGate`는 `nn.Linear`가 아니어서 원래 양자화되지 않는다.
- transformers 4.46의 skip 매칭 방식은 `key + "."`가 모듈 전체 이름에 포함되는지 검사하는 형태로 알려져 있다. 그러면 `layers.0.mlp`가 `layers.10.mlp`와 섞이지 않는다. **아래 개수 검증으로 반드시 확인한다.**
- 로드한 뒤 `transformers.__file__` 경로가 `.venv` 안인지 확인한다.

**완료 기준 (4050에서)**
| 검사 | 기대값 |
|---|---|
| NF4: `bnb.nn.Linear4bit` 개수 | **2112** (experts만). 다르면 `SKIP_ALL_LM`으로 바꾸고 **2196**(= 2112 + attention 48 + dense 3 + 공유 expert 33)인지 확인한 뒤 결정 내용을 README에 기록 |
| NF4: 로드 직후 `torch.cuda.memory_allocated()` | 약 2.9~3.3GB (비전 포함) |
| INT8: `bnb.nn.Linear8bitLt` 개수 | 2112 |
| INT8: 로드 직후 메모리 | 약 4.1~4.5GB |
| 비전 모듈 dtype | `sam_model`, `vision_model`, `projector`가 bfloat16이고 양자화되지 않음 |

---

### Phase 3 — SAM global attention 청크 패치 (`patches.py`)

**참조 구현** (원본 `Attention.forward`와 수학적으로 같다):
```python
import sys, types
import torch
import torch.nn.functional as F

def install_sam_chunked_attention(model, chunk: int) -> int:
    """SAM의 rel-pos global attention을 쿼리 청크 단위로 계산하도록 교체한다. 패치한 모듈 수를 반환."""
    sam = model.model.sam_model
    patched = 0
    for m in sam.modules():
        if type(m).__name__ != "Attention" or not getattr(m, "use_rel_pos", False):
            continue
        add_rel = sys.modules[type(m).__module__].add_decomposed_rel_pos   # 원격 코드 모듈의 함수 재사용
        orig_forward = m.forward

        def forward(self, x, _orig=orig_forward, _add_rel=add_rel):
            B, H, W, _ = x.shape
            L = H * W
            if L <= chunk:                       # window attention(14×14) 등 작은 입력은 원본 경로 사용
                return _orig(x)
            nh = self.num_heads
            qkv = self.qkv(x).reshape(B, L, 3, nh, -1).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.reshape(3, B * nh, L, -1).unbind(0)
            rel_h, rel_w = _add_rel(q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))
            q, k, v = (t.view(B, nh, L, -1) for t in (q, k, v))
            rel_h = rel_h.view(B, nh, L, H, 1)
            rel_w = rel_w.view(B, nh, L, 1, W)
            out = torch.empty_like(q)
            for s in range(0, L, chunk):
                e = min(s + chunk, L)
                bias = (rel_h[:, :, s:e] + rel_w[:, :, s:e]).reshape(B, nh, e - s, L)
                out[:, :, s:e] = F.scaled_dot_product_attention(q[:, :, s:e], k, v, attn_mask=bias)
                del bias
            x = out.view(B, nh, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
            return self.proj(x)

        m.forward = types.MethodType(forward, m)
        patched += 1
    return patched
```

**`scripts/verify_sam_patch.py`**
1. NF4 모델을 로드한다 (비전 부분은 BF16이므로 양자화 방식과 무관하다).
2. 고정 시드로 만든 `(1, 3, 1024, 1024)` bf16 입력을 `sam_model`에 넣어 원본 출력을 얻는다. 1024 해상도면 L=4096, bias 약 0.4GB라 원본으로도 돌아간다.
3. `install_sam_chunked_attention(model, chunk=1024)`을 적용하고 같은 입력으로 다시 실행한다.
4. `max abs diff`와 상대 오차를 출력하고 비교한다.
5. 2048 입력으로 패치된 `sam_model`을 실행하고 `torch.cuda.max_memory_allocated()`의 증가량을 측정한다.

**완료 기준**
- 패치된 모듈 수가 4개다 (global 2·5·8·11층. window 블록도 `use_rel_pos=True`라 같이 교체되지만, L=196 ≤ chunk이므로 원본 경로로 빠진다. 개수가 12개로 나오면 정상으로 보고 로그에 남긴다).
- 1024 입력에서 출력 상대 오차가 1e-2 미만이다 (bf16 허용 범위).
- 2048 입력에서 SAM 순전파 피크 증가량이 1.5GB 미만이고 OOM이 나지 않는다.

---

### Phase 4 — 생성 파이프라인 (`preprocess.py`, `generation.py`, `postprocess.py`, `cli.py`)

**4-1. 전처리** (원본 `infer_hf.py`와 똑같이 동작해야 함)
- `ImageOps.exif_transpose` → `flatten_alpha`(투명 영역은 흰색으로 합성) → `ImageOps.pad(img, (R, R), method=BICUBIC, color=(127,127,127))` → `outputs/<stem>/input.png`로 저장
- `R`의 기본값은 2048이다. `--resolution 1024`도 허용하되 "품질 미검증, 빠른 테스트용"이라는 경고를 출력한다.

**4-2. 비전 오프로드 훅** (`patches.py`)
```python
def install_vision_offload(model):
    """projector 순전파가 끝나면 SAM/CLIP을 CPU로 내린다. 디코딩 단계에서는 비전 모듈이 호출되지 않는다."""
    inner = model.model
    def _hook(module, args, output):
        inner.sam_model.to("cpu"); inner.vision_model.to("cpu")
        torch.cuda.empty_cache()
    return inner.projector.register_forward_hook(_hook)

def ensure_vision_on_gpu(model):
    """다음 이미지를 처리하기 전에 호출한다."""
    model.model.sam_model.to("cuda"); model.model.vision_model.to("cuda")
```
- 근거: [`UnlimitedSVGModel.forward`](file:///c:/python/SVG_make/docs/reference_hf/modeling_unlimitedsvg.py#L403-L477)는 `input_ids.shape[1] != 1`일 때(prefill)만 비전을 실행한다. 또 `crop_mode=False`에서는 projector가 한 번만 호출된다.
- 하위 모듈에 `.to()`를 쓰는 것은 bnb 제약을 받지 않는다 (제약은 최상위 PreTrainedModel에만 걸림). 비전 모듈은 양자화하지 않았으므로 문제없다.

**4-3. 생성 래퍼와 스트리머** (`generation.py`)
- 원본 `model.infer(...)`의 전처리와 토큰화를 **그대로 쓴다** (재구현하면 원본과 어긋날 위험이 있음). 대신 `model.generate`를 래핑해서 인자를 주입한다:
```python
from transformers import TextStreamer

class Utf8FileStreamer(TextStreamer):
    """생성되는 텍스트를 UTF-8 파일에 바로바로 기록하고, 토큰 수와 속도를 집계한다. OOM이나 중단이 생겨도 부분 결과가 남는다."""
    def __init__(self, tokenizer, path, log_every=500):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=False)
        self.f = open(path, "w", encoding="utf-8"); self.n = 0; self.log_every = log_every
        # 시작 시각 기록
    def put(self, value):
        if not self.next_tokens_are_prompt:      # prompt 이후 토큰만 센다
            self.n += value.numel()
            # log_every마다 "토큰 수 / 초당 토큰" 출력
        super().put(value)
    def on_finalized_text(self, text, stream_end=False):
        self.f.write(text); self.f.flush()
        if stream_end: self.f.close()

def wrap_generate(model, state):
    """state: dict(streamer=..., max_new_tokens=..., temperature=..., top_p=...)"""
    original = model.generate
    def generate(*args, **kwargs):
        kwargs.pop("temperature", None)            # infer()가 넘기는 0.0 제거
        kwargs.update(max_new_tokens=state["max_new_tokens"], no_repeat_ngram_size=0,
                      repetition_penalty=1.0, streamer=state["streamer"])
        if state["temperature"] > 0:
            kwargs.update(do_sample=True, temperature=state["temperature"], top_p=state.get("top_p", 1.0))
        else:
            kwargs.update(do_sample=False)
        return original(*args, **kwargs)
    model.generate = generate
```
- 호출 방식:
```python
raw = model.infer(tokenizer, prompt="<image> SVG:", image_file=str(input_png),
                  output_path=str(tmpdir), base_size=R, image_size=R,
                  crop_mode=False, eval_mode=True)
```
- `no_repeat_ngram_size=0`은 반드시 지킨다 (원본 기본값 35는 긴 출력에서 CPU 병목을 일으키고 SVG 반복 구조를 망가뜨린다).
- temperature 프리셋: `--preset cad|chart|diagram`이면 0.0, `--preset photo`면 0.6, `--temperature`를 직접 주면 그 값이 우선한다.

**4-4. 후처리** (`postprocess.py`)
- 정규식 `<svg\b.*?</svg>`(DOTALL)로 SVG를 추출 → `xml.etree.ElementTree.fromstring`으로 검증 → `output.svg`로 저장
- SVG가 없거나 미완성이면 `status="incomplete"`로 기록하고 `raw.txt`는 남긴다.
- `compare.html`: `input.png`와 `output.svg`를 `<img>` 두 개로 나란히 보여주는 정적 HTML (외부 의존성 없음)

**4-5. CLI** (`cli.py`)
```
uv run svg-make <이미지 또는 폴더> [--out outputs] [--model-dir models/Unlimited-SVG]
    [--profile auto|P6|P8|P10|P12] [--quant nf4|int8|bf16] [--sam-chunk N]
    [--max-new-tokens N] [--no-offload-vision] [--resolution 2048|1024]
    [--preset cad|chart|diagram|photo] [--temperature T] [--dry-run]
```
- 시작할 때 `PYTHONUTF8`이 설정되지 않았으면 `sys.stdout.reconfigure(encoding="utf-8")`을 호출한다.
- `--dry-run`: 모델을 로드하지 않고 GPU 정보, 선택된 프로파일, 예상 메모리 표(§2.1 계산식)만 출력한다. **3070/3080 사용자가 처음 실행할 명령**이다.
- 모델은 한 번만 로드하고, 폴더 입력이면 이미지를 순서대로 처리한다. 각 이미지 전에 `ensure_vision_on_gpu` → `torch.cuda.reset_peak_memory_stats()`를 호출한다.
- `torch.cuda.OutOfMemoryError`를 잡으면 `status="oom"`으로 기록하고, 부분 `raw.txt`를 보존하며, "한 단계 낮은 프로파일 또는 `--max-new-tokens` 축소"를 안내한 뒤 다음 이미지로 넘어간다. `KeyboardInterrupt`도 부분 결과를 저장한 뒤 종료한다.
- 이미지마다 `outputs/<stem>/run.json`을 남긴다: `{profile, quant, sam_chunk, offload_vision, resolution, temperature, new_tokens, seconds, tokens_per_sec, peak_alloc_gb, peak_reserved_gb, total_vram_gb, status, gpu_name, torch, transformers, bitsandbytes}`
- `peak_reserved / total > 0.95`이면 "Sysmem Fallback이 일어났을 수 있음" 경고를 출력한다.

**완료 기준**: `uv run svg-make samples\chart.png --resolution 1024 --max-new-tokens 2000`이 끝까지 실행되고 `run.json`과 `raw.txt`가 생긴다.

---

### Phase 5 — 4050에서 E2E 검증과 메모리 측정

**작업**
1. `scripts/make_test_images.py`로 `samples/`에 합성 이미지 3장을 만든다 (PIL로 그림. 한글 텍스트는 Windows 기본 폰트 `C:\Windows\Fonts\malgun.ttf` 사용):
   - `chart.png`: 막대 차트 + 축 라벨
   - `diagram.png`: 박스 4개와 화살표가 있는 플로차트 + 텍스트
   - `icon.png`: 투명 배경 RGBA 아이콘 (알파 처리 경로 검증용)
2. 기본 프로파일(P6)로 2048 해상도 전체 실행: `uv run svg-make samples --profile auto`
3. INT8 기능 테스트: `uv run svg-make samples\diagram.png --quant int8 --resolution 1024 --max-new-tokens 3000`
4. `scripts/bench.py`: 같은 이미지로 실행한 결과를 `outputs/bench.csv`에 추가한다 (프로파일, quant, 피크 메모리, 토큰 수, tok/s).
   - **측정값으로 보정**: 실측한 KV 토큰당 증가량과 SAM 피크로 §2.1 계산식의 상수를 갱신하고, `--dry-run` 예측 함수와 README 표에 반영한다.

**완료 기준**
- P6 + 2048로 3장 모두 OOM 없이 완료되고, 최소 2장에서 `status="ok"`, 유효한 `output.svg`가 나온다.
- 실행 중 `peak_reserved_gb`가 5.6GB 이하다.
- INT8 1024 테스트에서 `status`가 `ok` 또는 `incomplete`다 (짧은 토큰 제한 때문에 incomplete가 나오는 것은 허용, 크래시는 불허).
- `bench.csv`에 P6 기준 tok/s가 기록된다 (예상 범위 10~20 tok/s. 범위를 벗어나도 실패는 아니며 값만 기록).

---

### Phase 6 — RTX 3070 / 3080 대응 마무리

**작업**
1. `tests/test_profiles.py`: VRAM 값별 프로파일 선택을 검증한다.
   - total 6.0 → P6, 8.0 → P8, 10.0 → P10, 12.0 → P12, 16.0 → P12
   - total 10.0, free 8.2 → P8로 낮추고 경고가 생김
   - total 8.0, free 6.0 → P6으로 낮춤
   - `--quant` 덮어쓰기가 적용됨
2. `tests/test_postprocess.py`: 정상·미완성·쓰레기 문자열에서 SVG 추출이 기대대로 동작하는지 검증한다.
3. `README_windows.md`에 **실제 장비 체크리스트**를 추가한다 (3070/3080 사용자가 직접 수행):
   1. NVIDIA 드라이버 최신화 (cu124 휠은 드라이버 ≥ 551.61 필요)
   2. Sysmem Fallback 정책을 "사용 안 함"으로 설정
   3. `uv sync` → `uv run python scripts/check_env.py`
   4. `uv run svg-make samples --dry-run`으로 선택된 프로파일 확인
   5. `uv run svg-make samples` 실행 후 `outputs/*/run.json`의 `peak_reserved_gb`와 `status` 확인
   6. P10(3080 10GB)에서 OOM이 나면 `--profile P8`로 다시 실행하고 결과 공유
   7. P8에서 INT8이 너무 느리면 `--quant nf4`와 tok/s 비교
4. 노트북 사용 안내: 어댑터 연결, Windows 전원 모드 "최고 성능", NVIDIA 제어판에서 고성능 GPU 지정. 4050에서 측정된 전력 한도는 기본 55W, 최대 80W이며, 대기 상태에서는 28W로 표시되었다.

**완료 기준**: `uv run pytest`가 전부 통과하고, README에 프로파일 표, 체크리스트, 트러블슈팅이 들어 있다.

---

### Phase 7 (선택) — 속도 최적화

필수 범위를 다 끝낸 뒤에만 진행한다. **결과가 원본과 같은지(greedy 기준 토큰 일치) 검증이 필수**다.
- `DeepseekV2MoE.moe_infer`를 몽키패치한다. 디코딩 중(토큰 1개)에는 `tokens_per_expert.cpu().numpy()` 동기화(층마다 1회, 토큰당 11회)를 없애고, top-6 expert를 직접 인덱싱해 실행한다.
- 검증: 같은 입력, greedy, `max_new_tokens=1000`에서 패치 전후 토큰 시퀀스가 100% 일치하고, tok/s 개선율을 기록한다.

---

## 5. 산출물 체크리스트 (최종 완료 조건)

- [ ] `uv sync`만으로 `.venv`가 만들어지고, `scripts/check_env.py`가 통과한다.
- [ ] `models/Unlimited-SVG` 다운로드와 메타데이터 처리가 끝났다.
- [ ] `svg_make` 패키지와 `svg-make` CLI가 동작하고, `--dry-run`도 지원한다.
- [ ] SAM 패치 수치 검증 결과가 로그 또는 README에 기록되어 있다.
- [ ] P6(4050)에서 2048 해상도 E2E가 성공하고 `bench.csv`가 있다.
- [ ] INT8 경로 기능 테스트를 통과했다.
- [ ] `pytest`가 통과한다.
- [ ] `README_windows.md`에 설치, 사용법, 프로파일 표, 3070/3080 체크리스트, 트러블슈팅이 있다.

---

## 6. 하지 말 것

- WSL2, Docker, vLLM을 도입하지 않는다 (이번 목표는 Windows 네이티브).
- `flash-attn`, `triton-windows`를 설치하지 않는다 (필요 없음).
- transformers를 4.46.3에서 올리지 않는다.
- 원격 코드 `.py` 파일과 원본 클론을 직접 수정하지 않는다.
- bnb 모델에 `.cuda()`나 `.to()`를 최상위에서 호출하지 않는다.
- `crop_mode=True`(타일링)를 쓰지 않는다. 원본 README는 2048 global 단일 뷰만 지원한다고 밝히고 있다.

---

## 7. 위험 요소와 대응

| 위험 | 가능성 | 대응 |
|---|---|---|
| NF4로 좌표·작은 텍스트 정밀도 저하 | 중간 | P6에서는 `--max-new-tokens`를 줄이고 INT8을 시도할 수 있게 옵션 제공 (6GB에서 INT8 + 2048 + KV 30K는 빠듯함 → 16K로 제한하라고 README에 안내) |
| skip 모듈 매칭이 예상과 다름 | 낮음~중간 | Linear4bit 개수 검증 → 안 맞으면 `SKIP_ALL_LM`으로 대체 |
| bnb·accelerate와 torch 2.6 버전 충돌 | 낮음 | 해당 패키지만 버전 완화하고 `uv.lock`에 기록 |
| P10에서 데스크톱이 VRAM을 점유해 OOM | 중간 | free VRAM 기준 자동 다운그레이드 + OOM 시 안내 |
| Sysmem Fallback 때문에 OOM 대신 수십 배 느려짐 | 높음 (Windows 기본값) | 드라이버 설정 안내 + peak/total 경고 |
| 긴 출력이 반복 루프에 빠짐 | 중간 (사진류) | `--preset photo`(temperature 0.6), max_new_tokens 상한 |

---

## 8. 참고 파일 (사전 분석용 사본)

- 원본 추론 스크립트: [infer_hf.py](file:///c:/python/SVG_make/Unlimited-SVG/infer_hf.py), [README.md](file:///c:/python/SVG_make/Unlimited-SVG/README.md)
- 원격 코드 사본 (Phase 1 다운로드 후에는 `models/Unlimited-SVG/`의 파일을 기준으로 할 것):
  - [modeling_unlimitedsvg.py](file:///c:/python/SVG_make/docs/reference_hf/modeling_unlimitedsvg.py): `infer()` L703~, 비전 forward L403~
  - [deepencoder.py](file:///c:/python/SVG_make/docs/reference_hf/deepencoder.py): SAM `Attention` L780~847, `add_decomposed_rel_pos` L934~
  - [modeling_deepseekv2.py](file:///c:/python/SVG_make/docs/reference_hf/modeling_deepseekv2.py): `DeepseekV2MoE` L559~, `moe_infer` L629~

---

## 9. 트러블슈팅 표 (README에도 옮겨 적을 것)

| 증상 | 원인 | 조치 |
|---|---|---|
| `torch.cuda.is_available() == False` | CPU 휠이 설치됨 | `uv pip show torch`에서 버전이 `+cu124`인지 확인 → pyproject의 인덱스 설정 점검 후 `uv sync --reinstall-package torch` |
| `does not contain metadata` 오류 | shard 메타데이터 없음 | Phase 1의 `fix_safetensors_metadata.py` 실행 |
| `.to is not supported for 4-bit` | 최상위 `.cuda()` 호출 | `device_map={"": 0}`만 사용 |
| SAM 단계에서 OOM | 패치 미적용 또는 청크가 너무 큼 | `install_sam_chunked_attention`의 반환값 확인, `--sam-chunk 512` |
| 디코딩 후반에 OOM | KV 캐시 증가 | `--max-new-tokens` 축소 또는 한 단계 낮은 프로파일 |
| 갑자기 매우 느려짐 (GPU 사용률 낮음, 공유 GPU 메모리 증가) | Sysmem Fallback | 드라이버 정책 변경, 프로파일 낮추기 |
| `UnicodeEncodeError: 'cp949'` | 콘솔 인코딩 | `$env:PYTHONUTF8="1"` 또는 CLI의 `reconfigure` 확인 |
| `Torch was not compiled with flash attention` 경고 | Windows torch 빌드 특성 | 무시해도 됨 (mem-efficient SDPA 사용) |
| `ImportError: ... addict / easydict / einops` | 원격 코드 의존성 누락 | pyproject 의존성 확인 |
