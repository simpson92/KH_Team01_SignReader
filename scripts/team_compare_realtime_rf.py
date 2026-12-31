# ==================================================
# scripts/team_compare_realtime_rf.py — 기존 방식과 실시간 모델 비교
# ==================================================
# PR과 정리 문서에 적은 숫자를 누구나 다시 계산할 수 있게 하는 코드입니다. (모델 저장 안 함)
#
# 방법: S01 · S03 · S04 · S05를 한 명씩 빼고 학습 → 빠진 사람으로 시험 → 네 번의 결과를 합침
#   기존 = 영상 전체로 학습 + 7일차 설정 (5초)
#   개선 = 1.5초 조각으로 학습 + 전광판 설정
# 시험은 녹화한 관절 앞뒤에 대기 시간을 붙인 "모의 실시간"입니다. 폰 카메라 정확도가 아닙니다.
# 실행: uv run python scripts/team_compare_realtime_rf.py   (몇 분 걸림)
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.team_train_realtime_rf import (
    CONFIG_PATH,
    FPS,
    IDLE_BEFORE,
    SEED,
    check_stream,
    load_streams,
    make_training_set,
    summarize,
    window_vector,
)
from src.team_realtime_utils import CONFIG_PATH as DAY07_CONFIG_PATH
from src.team_realtime_utils import load_runtime_config


def whole_clip_set(streams: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """6일차 방식: 대기 시간을 뺀 영상 전체 = 학습 데이터 1개"""
    x = [window_vector(stream["features"], IDLE_BEFORE + stream["clip_frames"] - 1, stream["clip_frames"])
         for stream in streams]
    return np.array(x), np.array([stream["label"] for stream in streams])


def main() -> None:
    streams = load_streams("train") + load_streams("val")
    for name, config_path in (("기존", DAY07_CONFIG_PATH), ("개선", CONFIG_PATH)):
        config = load_runtime_config(config_path)
        length = round(config["window_seconds"] * FPS)
        results = []
        for subject in sorted({stream["subject"] for stream in streams}):
            others = [stream for stream in streams if stream["subject"] != subject]
            x, y = (whole_clip_set(others) if name == "기존"
                    else make_training_set(others, length, np.random.default_rng(SEED)))
            model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1)
            model.fit(x, y)
            results += [(stream, check_stream(model, stream, config, length))
                        for stream in streams if stream["subject"] == subject]

        # 신호가 시작된 뒤 정답이 확정되기까지 걸린 시간
        delays = [(found[stream["label"]] - int(stream["is_signal"].argmax())) / FPS
                  for stream, found in results if stream["label"] in found]
        print(f"[{name}]", " · ".join(f"{key} {count}" for key, count in summarize(results).items()),
              f"· 확정까지 중앙값 {np.median(delays):.1f}초")


if __name__ == "__main__":
    main()
