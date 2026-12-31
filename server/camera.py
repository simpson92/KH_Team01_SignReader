# ==================================================
# server/camera.py — IP Webcam에서 "가장 최근 화면"만 읽기
# ==================================================
# 왜 별도 스레드인가요?
#   카메라는 화면을 계속 보내는데 AI가 그보다 느리면, 밀린 화면이 쌓여 점점 과거를 보게 됩니다.
#   그래서 한 스레드는 쉬지 않고 읽어 최신 화면으로 덮어쓰고, AI는 필요할 때 최신 것만 가져갑니다.
import threading
from urllib.parse import urlsplit

import cv2

RECONNECT_SEC = 2      # 끊겼을 때 다시 연결하는 간격 (설계 문서 ER-01)
TIMEOUT_MS = 5000      # 카메라가 이 시간 동안 응답하지 않으면 끊긴 것으로 봄


def normalize_camera_url(text: str) -> str:
    """'192.168.0.10:8080' 처럼 짧게 적어도 'http://192.168.0.10:8080/video'로 맞춤"""
    url = text.strip()
    if "://" not in url:
        url = f"http://{url}"
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("카메라 주소를 확인하세요. 예: http://192.168.0.10:8080/video")
    # 주소만 적은 경우 IP Webcam의 영상 경로를 붙임
    return url.rstrip("/") + "/video" if parts.path in ("", "/") else url


class LatestFrameCamera:
    def __init__(self, url: str):
        self.url = url
        self.connected = False
        self._frame = None
        self._frame_id = 0                       # 새 화면이 올 때마다 1씩 증가
        self._new_frame = threading.Condition()  # "새 화면 왔어요" 알림 + 동시에 쓰지 않게 잠금
        self._stop = threading.Event()
        threading.Thread(target=self._read_loop, daemon=True).start()

    def _read_loop(self) -> None:
        while not self._stop.is_set():
            capture = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, TIMEOUT_MS,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, TIMEOUT_MS,
            ])
            while not self._stop.is_set():
                success, frame = capture.read()
                if not success:
                    break
                with self._new_frame:
                    self._frame = frame
                    self._frame_id += 1
                    self.connected = True
                    self._new_frame.notify_all()
            capture.release()
            self.connected = False
            self._stop.wait(RECONNECT_SEC)

    def wait_new_frame(self, last_id: int, timeout: float = 0.5):
        """last_id보다 새로운 화면을 기다림 → (화면, 번호). 시간 안에 안 오면 (None, last_id)"""
        with self._new_frame:
            if not self._new_frame.wait_for(lambda: self._frame_id > last_id, timeout):
                return None, last_id
            return self._frame, self._frame_id

    def stop(self) -> None:
        self._stop.set()
