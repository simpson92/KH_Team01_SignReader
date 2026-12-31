# ==================================================
# scripts/team_train_realtime_rf.py — 실시간 전광판용 RF 학습
# ==================================================
# 왜 따로 학습하나요?
#   6일차 모델은 "잘 잘린 영상 전체(약 5초)"를 보고 배웠습니다.
#   실시간에서는 신호(약 1.5초)가 대기 자세 · 시계 정지 동작과 섞여 들어와 확신이 떨어집니다.
#   그래서 실시간과 똑같이 "1.5초 조각"을 잘라서 학습합니다.
#
# 조각의 정답 (구간 라벨 team01_labels.csv 사용)
#   신호 구간이 충분히 들어간 조각          → 그 신호 (A01~A15)
#   대기 · 시계 정지 · 전환 · 일상 동작 조각 → N00 (신호 없음)
#
# 사람 나누기는 팀 규칙 그대로: Train S01·S03·S04 / 확인 S05. Test S02는 쓰지 않습니다.
# 실행: uv run python scripts/team_train_realtime_rf.py
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.realtime_utils import PredictionStabilizer
from src.sequence_utils import (
    build_frame_feature_matrix,
    flatten_sequence,
    resample_sequence,
    sequence_feature_names,
)
from src.team_realtime_utils import SPLIT_DIR, load_runtime_config

CONFIG_PATH = ROOT / "configs" / "team01_realtime_web.json"
LABELS_PATH = ROOT / "reports" / "team_projects" / "team01" / "main" / "labels" / "team01_labels.csv"
FPS = 30
STEPS = 30
SEED = 42
IDLE_BEFORE, IDLE_AFTER = 5 * FPS, int(2.5 * FPS)   # 영상 앞뒤에 붙일 대기 시간

# 영상 하나에서 뽑는 조각 수. N00을 넉넉히 뽑아야 일상 동작을 신호로 착각하는 일이 줄어듭니다.
SIGNAL_WINDOWS, REST_WINDOWS, DAILY_WINDOWS = 6, 10, 60


def repeat_idle(frames: np.ndarray, count: int) -> np.ndarray:
    """짧은 대기 자세를 앞→뒤→앞으로 이어 붙여 count개 Frame으로 늘림"""
    back_and_forth = np.concatenate([frames, frames[::-1]])
    return back_and_forth[np.arange(count) % len(back_and_forth)]


def load_streams(split: str) -> list[dict]:
    """영상마다 '대기 → 영상 → 대기'로 이어진 실시간 같은 흐름을 만듦"""
    all_labels = pd.read_csv(LABELS_PATH, encoding="utf-8-sig")
    streams = []
    for clip in pd.read_csv(SPLIT_DIR / f"{split}.csv", encoding="utf-8-sig").to_dict("records"):
        path = ROOT / clip["keypoint_csv"]
        if not path.exists():
            raise SystemExit(f"{path} 없음 — 먼저 실행: uv run python scripts/day05_team_export_keypoints.py")
        valid, frame_ids = build_frame_feature_matrix(pd.read_csv(path, encoding="utf-8-sig"))
        valid = np.asarray(valid, dtype=float)
        count = int(clip["frame_count"])
        features = np.stack([np.interp(np.arange(count), frame_ids, column) for column in valid.T], axis=1)

        labels = np.full(count, "X", dtype=object)
        for row in all_labels[all_labels["clip_id"] == clip["clip_id"]].itertuples():
            labels[row.start_frame:row.end_frame + 1] = row.label

        # 신호 영상은 첫 N00 구간, 일상 동작은 처음 10 Frame을 대기 자세로 사용
        moving = np.flatnonzero(labels != "N00")
        idle_count = int(np.clip(moving[0] if len(moving) else 10, 3, 25))
        streams.append({
            "subject": clip["subject"],
            "label": clip["train_label"],
            "clip_frames": count,
            "features": np.concatenate([repeat_idle(features[:idle_count], IDLE_BEFORE), features,
                                        repeat_idle(features[-12:][::-1], IDLE_AFTER)]),
            "is_signal": np.concatenate([np.zeros(IDLE_BEFORE, bool),
                                         (labels == clip["train_label"]) & (clip["train_label"] != "N00"),
                                         np.zeros(IDLE_AFTER, bool)]),
        })
    return streams


def window_vector(features: np.ndarray, end: int, length: int) -> np.ndarray:
    """end Frame에서 끝나는 length개 Frame → 모델 입력 1,140개 (실시간과 같은 함수)"""
    frame_ids = np.arange(end - length + 1, end + 1)
    return flatten_sequence(resample_sequence(features[frame_ids], frame_ids, target_steps=STEPS))


def make_training_set(streams: list[dict], length: int, rng) -> tuple[np.ndarray, np.ndarray]:
    x, y = [], []

    def add(stream, ends, count, label, vary_speed):
        for end in rng.choice(ends, count):
            # 동작이 빠르거나 느린 사람도 알아보도록 길이를 ±15% 바꿔 가며 자름
            size = round(length * rng.uniform(0.85, 1.15)) if vary_speed else length
            x.append(window_vector(stream["features"], int(end), size))
            y.append(label)

    for stream in streams:
        ends = np.arange(length * 2, len(stream["features"]))
        clip_end = IDLE_BEFORE + stream["clip_frames"]
        if stream["label"] == "N00":
            add(stream, ends[(ends >= IDLE_BEFORE + length // 2) & (ends < clip_end + length // 2)],
                DAILY_WINDOWS, "N00", True)
            continue
        total = np.concatenate([[0], np.cumsum(stream["is_signal"])])
        # 조각 안에 들어간 신호의 비율 (신호가 조각보다 짧으면 신호 길이 기준)
        ratio = (total[ends + 1] - total[ends + 1 - length]) / min(length, total[-1])
        add(stream, ends[ratio >= 0.7], SIGNAL_WINDOWS, stream["label"], True)
        add(stream, ends[(ratio <= 0.05) & (ends >= IDLE_BEFORE)], REST_WINDOWS, "N00", False)
        add(stream, ends[ends < IDLE_BEFORE], 1, "N00", False)
    return np.array(x), np.array(y)


def check_stream(model, stream: dict, config: dict, length: int) -> dict[str, int]:
    """실시간처럼 0.25초마다 예측 → {확정된 신호: 처음 확정된 Frame}"""
    step = config["prediction_interval_sec"] * FPS
    ends = np.arange(length, len(stream["features"]), step).astype(int)
    probabilities = model.predict_proba(np.array([window_vector(stream["features"], end, length) for end in ends]))
    stabilizer = PredictionStabilizer(config["stabilization_buffer"], config["stabilization_min_votes"])
    confirmed = {}
    for end, row in zip(ends, probabilities):
        label = model.classes_[row.argmax()] if row.max() >= config["confidence_threshold"] else "UNKNOWN"
        stable = stabilizer.update(label)
        if stable not in ("N00", "UNKNOWN"):
            confirmed.setdefault(stable, int(end))
    return confirmed


def summarize(results: list[tuple[dict, dict]]) -> dict[str, int]:
    """(영상 흐름, 확정된 신호) 목록 → 개수 요약"""
    signals = [(stream["label"], set(found)) for stream, found in results if stream["label"] != "N00"]
    daily = [found for stream, found in results if stream["label"] == "N00"]
    return {
        "수신호": len(signals),
        "정답만 확정": sum(found == {label} for label, found in signals),
        "틀린 신호 포함": sum(bool(found - {label}) for label, found in signals),
        "확정 못 함": sum(not found for _, found in signals),
        "일상 동작": len(daily),
        "일상 동작 착각": sum(bool(found) for found in daily),
    }


def main() -> None:
    config = load_runtime_config(CONFIG_PATH)
    length = round(config["window_seconds"] * FPS)

    x, y = make_training_set(load_streams("train"), length, np.random.default_rng(SEED))
    print(f"학습 조각 {len(x)}개 (N00 {np.sum(y == 'N00')}개)")
    model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1)
    model.fit(x, y)
    model.n_jobs = 1   # 실시간은 한 번에 한 조각만 예측하므로 나눠서 계산하면 오히려 느림

    model_dir = ROOT / config["model_dir"]
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / config["model_file"])
    info = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "train_subjects": ["S01", "S03", "S04"],
        "window_seconds": config["window_seconds"],
        "train_windows": len(x),
        "feature_count": x.shape[1],
        "sequence_steps": STEPS,
        "classes": [str(name) for name in model.classes_],
    }
    (model_dir / "rf_training_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    (model_dir / "rf_feature_columns.json").write_text(json.dumps(sequence_feature_names(STEPS)), encoding="utf-8")
    print(f"저장: {model_dir / config['model_file']}")

    # S05로 실시간처럼 확인
    results = [(stream, check_stream(model, stream, config, length)) for stream in load_streams("val")]
    print("S05 확인:", " · ".join(f"{name} {count}" for name, count in summarize(results).items()))


if __name__ == "__main__":
    main()
