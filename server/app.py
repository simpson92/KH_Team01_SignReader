# ==================================================
# server/app.py — 실시간 전광판 서버 (FastAPI + WebSocket)
# ==================================================
# 실행:  uv run uvicorn server.app:app --port 8010 --timeout-graceful-shutdown 2
# 화면:  http://localhost:8010
# 응답 모양은 docs/referee/05_시스템_아키텍처.md 6장을 따릅니다.
import asyncio
import csv
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from server.camera import normalize_camera_url
from server.pipeline import SignPipeline

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
SEND_INTERVAL_SEC = 0.25   # 결과를 보내는 간격 (설계 문서의 Stride)
VIDEO_INTERVAL_SEC = 1 / 15   # 영상은 초당 15장이면 충분

# 신호 이름은 코드에 다시 적지 않고 팀 정의표에서 읽습니다. 예: {"A03": "U파울"}
with (ROOT / "configs" / "team01_action_classes.csv").open(encoding="utf-8-sig", newline="") as file:
    SIGNAL_NAMES = {row["action_id"]: row["label_ko"] for row in csv.DictReader(file)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 모델은 무거우니 서버를 켤 때 한 번만 불러옵니다. (파일이 없으면 여기서 멈추고 이유를 알려 줌)
    app.state.pipeline = SignPipeline(SIGNAL_NAMES)
    yield
    app.state.pipeline.stop()


app = FastAPI(title="RefSign 실시간 전광판", lifespan=lifespan)


class CameraRequest(BaseModel):
    url: str


# --------------------------------------------------
# HTTP 주소
# --------------------------------------------------
@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health():
    result = app.state.pipeline.result()
    return {
        "status": "ok",
        "camera_connected": result["camera_connected"],
        "model_version": app.state.pipeline.config["model_file"],
        "fps": result["fps"],
    }


@app.get("/api/signals")
def signals():
    return [{"label": label, "name_ko": name} for label, name in SIGNAL_NAMES.items()]


# ---------- 버튼 3개 ----------
@app.post("/api/camera")
def start_camera(body: CameraRequest):
    try:
        url = normalize_camera_url(body.url)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    app.state.pipeline.start(url)
    return {"ok": True}


@app.post("/api/stop")
def stop_camera():
    app.state.pipeline.stop()
    return {"ok": True}


@app.post("/api/reset")
def reset():
    app.state.pipeline.reset()
    return {"ok": True}


# ---------- 카메라 영상 (JPEG를 계속 이어 보내는 MJPEG 방식) ----------
@app.get("/video_feed")
def video_feed():
    async def frames():
        last = None
        while app.state.pipeline.camera is not None:
            jpeg = app.state.pipeline.jpeg
            if jpeg is not None and jpeg is not last:
                last = jpeg
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            await asyncio.sleep(VIDEO_INTERVAL_SEC)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


# --------------------------------------------------
# WebSocket: 연결을 열어 둔 채 0.25초마다 결과를 보냄
# --------------------------------------------------
@app.websocket("/ws/result")
async def send_results(websocket: WebSocket):
    await websocket.accept()
    pipeline = app.state.pipeline
    # 확정 화면이 떠 있을 때 새로고침한 경우에는 그 판정을 한 번 다시 보내 줌
    sent_id = pipeline.confirm_id - (pipeline.state == "confirmed")
    try:
        while True:
            result = pipeline.result()
            if pipeline.confirm_id != sent_id:   # 새로 확정된 판정은 한 번만 보냄
                sent_id = pipeline.confirm_id
                result["confirmed"] = pipeline.confirmed
            await websocket.send_json(result)
            # time.sleep()을 쓰면 서버 전체가 멈춥니다. await는 기다리는 동안 다른 요청을 처리합니다.
            await asyncio.sleep(SEND_INTERVAL_SEC)
    except WebSocketDisconnect:
        pass   # 브라우저를 닫거나 새로고침한 경우 → 정상 종료


# app.js 같은 화면 파일 (위의 주소들보다 뒤에 두어야 함)
app.mount("/", StaticFiles(directory=WEB_DIR), name="web")
