# ==================================================
# server/pipeline.py — 화면 → 수신호 판정
# ==================================================
# 계산은 7일차 day07_team_ip_webcam.py와 같은 함수를 그대로 씁니다.
#   화면 → 세로 회전 → YOLO Pose → 38-D → 최근 1.5초 모으기 → RF 예측 → 다수결
# 모델은 scripts/team_train_realtime_rf.py로 만든 실시간 전용 모델입니다.
# 다른 점: PC 창에 그리는 대신, 최신 결과를 보관해 두고 app.py가 꺼내 웹으로 보냅니다.
# 판정 규칙(RT-..)은 docs/referee/04_특징_모델_설계서.md 9장을 따릅니다.
import csv
import logging
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

from server.camera import LatestFrameCamera
from src.common import load_config
from src.realtime_utils import FPSMeter, PredictionStabilizer, TimedFeatureBuffer, predict_from_window
from src.team_realtime_utils import (
    ensure_portrait,
    fit_height,
    load_model_bundle,
    load_pose_backend,
    load_runtime_config,
    resolve_settings,
    team_frame_feature_from_pose,
)

logger = logging.getLogger("uvicorn.error")

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "team01_realtime_web.json"
RECORD_DIR = ROOT / "data" / "team_projects" / "team01" / "main" / "realtime_log"   # data/는 Git 제외

NO_PERSON_SEC = 0.5       # 사람이 이 시간 넘게 안 보이면 초기화 (RT-03)
CONFIRM_HOLD_SEC = 3.0    # 확정된 신호를 전광판에 최소 이만큼 보여 줌
VIDEO_HEIGHT = 720        # 웹으로 보내는 영상 높이 (YOLO에는 원본을 넣음)


class SignPipeline:
    def __init__(self, signal_names: dict[str, str]):
        self.signal_names = signal_names
        self.config = load_runtime_config(CONFIG_PATH)
        self.settings = resolve_settings(self.config)
        self.bundle = load_model_bundle(self.config)
        self.pose_predict = load_pose_backend(load_config())

        self.camera = None
        self.jpeg = None            # 웹으로 보낼 최신 영상 한 장
        self.message = ""           # 화면에 보여 줄 안내 문구
        self.confirmed = None       # 마지막으로 확정된 판정
        self.confirm_id = 0         # 확정될 때마다 1씩 증가 → app.py가 새 판정인지 구분
        # 이보다 느리면 1.5초 안에 화면이 부족해서 예측을 시작하지 못함 (10장 ÷ 1.5초 ≒ 초당 7장)
        self.min_fps = self.settings["min_valid_features"] / self.settings["window_seconds"]
        self.fps = 0.0
        self._thread = None
        self._button_lock = threading.Lock()   # 시작 · 정지가 겹치면 하나씩 차례로 처리
        self._reset_requested = threading.Event()
        self._clear()

    # ---------- 버튼 ----------
    def start(self, url: str) -> None:
        with self._button_lock:
            self._stop_camera()
            self.message = ""
            self.camera = LatestFrameCamera(url)
            self._thread = threading.Thread(target=self._run, args=(self.camera,), daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._button_lock:
            self._stop_camera()

    def _stop_camera(self) -> None:
        if self.camera is None:
            return
        self.camera.stop()
        self.camera = None
        self._thread.join()         # 처리 중이던 화면이 끝날 때까지 기다림
        self.jpeg = None
        self.fps = 0.0
        self._clear()

    def reset(self) -> None:
        # 인식 스레드가 쓰는 값을 여기서 바로 지우면 충돌할 수 있어, 표시만 해 두고 스레드가 지움
        self._reset_requested.set()

    # ---------- 화면에 보낼 결과 ----------
    def result(self) -> dict:
        camera = self.camera
        return {
            "ts": time.time(),
            "person_detected": self.state != "idle",
            "state": self.state,
            "top3": self.top3,
            "confirmed": None,      # 새 판정일 때만 app.py가 채움
            "fps": round(self.fps, 1),
            "too_slow": 0 < self.fps < self.min_fps,
            "running": camera is not None,
            "camera_connected": camera is not None and camera.connected,
            "message": self.message,
        }

    # ---------- 인식 ----------
    def _clear(self) -> None:
        """모아 둔 화면과 판정을 모두 비움"""
        self.feature_buffer = TimedFeatureBuffer(self.settings["window_seconds"])
        self.stabilizer = PredictionStabilizer(self.settings["stabilization_buffer"],
                                               self.settings["stabilization_min_votes"])
        self.state = "idle"
        self.top3 = []
        self._last_signal = ""          # 같은 신호를 두 번 기록하지 않기 위해 기억 (RT-09)
        self._last_prediction = float("-inf")
        self._confirmed_at = float("-inf")

    def _run(self, camera: LatestFrameCamera) -> None:
        try:
            self._recognize(camera)
        except Exception:
            logger.exception("인식 중 오류")
            camera.stop()
            self.camera = None
            self._clear()
            self.message = "인식 중 오류가 났어요. 터미널 내용을 확인하세요."

    def _recognize(self, camera: LatestFrameCamera) -> None:
        # 시각은 "시작 후 지난 초"로 셈. 7일차 버퍼가 시각을 float32로 저장해서 큰 숫자를 넣으면 정밀도가 떨어짐
        started = time.perf_counter()
        frame_id = 0
        last_person = 0.0
        fps_meter = FPSMeter()

        while self.camera is camera:
            if self._reset_requested.is_set():
                self._reset_requested.clear()
                self._clear()

            frame, frame_id = camera.wait_new_frame(frame_id)
            if frame is None:
                if not camera.connected:    # 끊긴 동안의 옛 동작이 섞이지 않게 비움 (ER-01)
                    self._clear()
                continue

            now = time.perf_counter() - started
            frame, _ = ensure_portrait(frame, self.config["expect_portrait"], self.config["landscape_rotation"])
            pose = self.pose_predict(frame)
            self.fps = fps_meter.update(now)
            _, encoded = cv2.imencode(".jpg", fit_height(pose.plot(), VIDEO_HEIGHT))
            self.jpeg = encoded.tobytes()

            if len(pose.boxes) > 0:
                last_person = now
            elif now - last_person > NO_PERSON_SEC:
                self._clear()
                continue

            self.feature_buffer.append(now, team_frame_feature_from_pose(pose, self.config["main_person"]))
            self._judge(now)

    def _judge(self, now: float) -> None:
        """최근 1.5초로 예측하고 화면 상태를 정함"""
        s = self.settings
        if not self.feature_buffer.is_ready(
            min_window_fill_ratio=s["min_window_fill_ratio"],
            min_valid_feature_ratio=s["min_valid_feature_ratio"],
            min_valid_features=s["min_valid_features"],
        ):
            self.state = "judging"      # 아직 영상이 충분히 모이지 않음
            return
        if now - self._last_prediction < s["prediction_interval_sec"]:
            return
        self._last_prediction = now

        label, _, _, probs = predict_from_window(
            self.bundle["model"], self.feature_buffer, self.bundle["sequence_steps"], s["confidence_threshold"])
        stable = self.stabilizer.update(label)
        ranked = sorted(zip(self.bundle["model"].classes_, probs), key=lambda pair: pair[1], reverse=True)
        self.top3 = [{"label": str(name), "prob": round(float(prob), 3)} for name, prob in ranked[:3]]

        if stable == "N00":
            self._last_signal = ""      # 신호가 끝남 → 같은 신호를 다시 해도 새 판정으로 봄 (RT-09)
        elif stable != "UNKNOWN":
            if stable != self._last_signal:
                self._last_signal = stable
                self.confirmed = {"labels": [stable], "display": self.signal_names[stable]}
                self.confirm_id += 1
                self._save_record(stable, ranked)
            self._confirmed_at = now

        if now - self._confirmed_at < CONFIRM_HOLD_SEC:
            self.state = "confirmed"
        else:
            self.state = "uncertain" if label == "UNKNOWN" else "judging"   # RT-06

    def _save_record(self, label: str, ranked: list) -> None:
        """확정된 판정 한 건을 오늘 날짜 CSV에 한 줄 추가 (영상 · 얼굴은 저장하지 않음)"""
        now = datetime.now()
        path = RECORD_DIR / f"{now:%Y-%m-%d}.csv"
        try:
            RECORD_DIR.mkdir(parents=True, exist_ok=True)
            is_new = not path.exists()
            # utf-8-sig: 엑셀에서 한글이 깨지지 않게 함
            with path.open("a", encoding="utf-8-sig" if is_new else "utf-8", newline="") as file:
                writer = csv.writer(file)
                if is_new:
                    writer.writerow(["시각", "신호", "이름", "확률", "예측 상위 3개"])
                writer.writerow([
                    f"{now:%Y-%m-%d %H:%M:%S}", label, self.signal_names[label], f"{dict(ranked)[label]:.2f}",
                    " / ".join(f"{name} {prob:.2f}" for name, prob in ranked[:3]),
                ])
        except OSError:
            # 기록에 실패해도 인식은 멈추지 않게 함
            logger.exception("판정 기록 저장 실패: %s", path)
