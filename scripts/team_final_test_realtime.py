# ==================================================
# scripts/team_final_test_realtime.py — 실시간 모델 파이널 테스트 (S02, 한 번만)
# ==================================================
# 연습 (S05, 저장 안 함):  uv run python scripts/team_final_test_realtime.py
# 파이널 (S02, 한 번만):   uv run python scripts/team_final_test_realtime.py --final
#
# 이미 학습해 둔 실시간 모델을 그대로 불러와 "모의 실시간"으로 시험합니다. 학습은 하지 않습니다.
# 결과 파일이 이미 있으면 다시 실행되지 않습니다. 결과를 보고 설정을 고친 뒤 다시 시험하면 안 됩니다 (결정 기록 E6).
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.team_train_realtime_rf import CONFIG_PATH, FPS, check_stream, load_streams, summarize
from src.team_realtime_utils import load_model_bundle, load_runtime_config

RESULT_DIR = ROOT / "reports" / "team_projects" / "team01" / "main" / "realtime"
LOCKED_FILES = ["configs/team01_realtime_web.json", "scripts/team_train_realtime_rf.py",
                "scripts/team_final_test_realtime.py", "server/pipeline.py"]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="S02로 파이널 테스트 (한 번만)")
    is_final = parser.parse_args().final

    summary_path = RESULT_DIR / "final_test_summary.txt"
    if is_final and summary_path.exists():
        raise SystemExit(f"[STOP] 파이널 테스트는 이미 끝났습니다: {summary_path}")
    if is_final and git("status", "--porcelain", "--", *LOCKED_FILES):
        raise SystemExit("[STOP] 커밋하지 않은 변경이 있습니다. 먼저 커밋해서 잠근 뒤 실행하세요.")

    config = load_runtime_config(CONFIG_PATH)
    bundle = load_model_bundle(config)
    length = round(config["window_seconds"] * FPS)
    results = [(stream, check_stream(bundle["model"], stream, config, length))
               for stream in load_streams("test" if is_final else "val")]

    subject = results[0][0]["subject"]
    lines = [
        f"실시간 모델 {'파이널 테스트' if is_final else '연습'} — {subject} (모의 실시간, 폰 카메라 정확도 아님)",
        f"실행: {datetime.now():%Y-%m-%d %H:%M} · 커밋: {git('rev-parse', '--short', 'HEAD')}"
        f" · 모델 학습: {bundle['training_info']['trained_at']}",
        *(f"{name}: {count}" for name, count in summarize(results).items()),
        "",
        "동작별 정답만 확정",
    ]
    for label in sorted({stream["label"] for stream, _ in results} - {"N00"}):
        found_list = [set(found) for stream, found in results if stream["label"] == label]
        lines.append(f"{label}: {sum(found == {label} for found in found_list)} / {len(found_list)}")
    print("\n".join(lines))

    if is_final:
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        pd.DataFrame([{"정답": stream["label"], "확정된 신호": " ".join(sorted(found)) or "-"}
                      for stream, found in results]).to_csv(
            RESULT_DIR / "final_test_clips.csv", index=False, encoding="utf-8-sig")
        print(f"\n저장: {RESULT_DIR}")
    else:
        print("\n연습이라 저장하지 않았습니다. S02 파이널은 --final을 붙입니다.")


if __name__ == "__main__":
    main()
