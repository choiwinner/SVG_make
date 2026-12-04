"""단일 safetensors 파일의 메타데이터 누락(None)을 점검하고 필요 시 보정하는 스크립트."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="safetensors 메타데이터를 점검하고 누락 시 {'format': 'pt'}를 추가합니다."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/Unlimited-SVG"),
        help="모델 디렉터리 경로 (기본값: models/Unlimited-SVG)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="수정하지 않고 메타데이터 상태만 확인합니다.",
    )
    args = parser.parse_args()

    shards = sorted(args.model_dir.glob("model*.safetensors"))
    if not shards:
        print(f"[오류] {args.model_dir}에서 model*.safetensors 파일을 찾을 수 없습니다.")
        return 1

    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as f:
            meta = f.metadata()
        print(f"파일: {shard} | 메타데이터: {meta}")

        if meta is not None and meta.get("format") == "pt":
            print("-> 메타데이터가 정상입니다. 수정이 필요하지 않습니다.")
            continue

        if args.check_only:
            print("-> [주의] 메타데이터가 누락되어 있습니다. --check-only 없이 실행하여 보정하세요.")
            return 2

        print("[안내] 메타데이터 보정에는 피크 RAM 약 7GB와 추가 디스크 약 7GB가 필요합니다.")
        backup = shard.with_suffix(shard.suffix + ".orig")
        if not backup.exists():
            print(f"원본 백업 중: {shard} -> {backup}")
            shutil.move(str(shard), str(backup))
        else:
            print(f"기존 백업 파일을 사용합니다: {backup}")

        print("가중치 읽는 중...")
        tensors = load_file(str(backup), device="cpu")
        new_meta = dict(meta) if meta else {}
        new_meta["format"] = "pt"

        print(f"메타데이터({new_meta})를 포함하여 다시 저장 중: {shard}")
        save_file(tensors, str(shard), metadata=new_meta)
        del tensors

        with safe_open(shard, framework="pt", device="cpu") as f:
            verified = f.metadata()
        print(f"검증 결과 메타데이터: {verified}")
        if not verified or verified.get("format") != "pt":
            print("[오류] 메타데이터 저장 검증에 실패했습니다.")
            return 1

        print(
            f"[완료] 보정이 완료되었습니다. 정상 동작을 확인한 뒤 백업 파일({backup})을 "
            "삭제하여 디스크 공간을 확보할 수 있습니다."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
