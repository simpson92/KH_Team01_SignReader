// ==================================================
// web/app.js — 서버가 보내는 판정 결과를 전광판에 표시
// ==================================================
// 1. /api/signals 에서 신호 이름표를 받음 (A03 → U파울)
// 2. /ws/result 에 연결하고, 결과가 올 때마다 화면을 다시 그림
// 3. 연결이 끊기면 2초 뒤 자동으로 다시 연결
// 4. 시작 · 정지 · 초기화 버튼은 서버에 POST 요청을 보냄

const board = document.getElementById("board");
const boardState = document.getElementById("board-state");
const boardName = document.getElementById("board-name");
const connection = document.getElementById("connection");
const top3List = document.getElementById("top3");
const historyList = document.getElementById("history");
const videoImage = document.getElementById("video-image");
const videoText = document.getElementById("video-text");
const cameraUrl = document.getElementById("camera-url");
const cameraError = document.getElementById("camera-error");
const fpsText = document.getElementById("fps");
const startButton = document.getElementById("start");
const stopButton = document.getElementById("stop");
const resetButton = document.getElementById("reset");

const RECONNECT_MS = 2000;
const HISTORY_LIMIT = 4;

let signalNames = {};        // { A03: "U파울", ... }
let lastConfirmed = "";      // 마지막으로 확정된 신호 이름

// 태그를 만들고 글자를 넣음 (innerHTML 대신 textContent → 안전)
function makeElement(tag, text = "", className = "") {
  const element = document.createElement(tag);
  element.textContent = text;
  element.className = className;
  return element;
}

// ---------- 큰 전광판 ----------
function showBoard(state, stateText, nameText) {
  board.className = state;   // CSS가 이 이름을 보고 색을 바꿈
  // 글자가 바뀔 때만 고침 (0.25초마다 고치면 화면 읽기 프로그램이 계속 다시 읽음)
  if (boardState.textContent !== stateText) boardState.textContent = stateText;
  if (boardName.textContent !== nameText) boardName.textContent = nameText;
}

function renderBoard({ running, camera_connected, state }) {
  if (!running) showBoard("idle", "대기", "시작 전");
  else if (!camera_connected) showBoard("idle", "카메라", "연결하는 중");
  else if (state === "confirmed" && lastConfirmed) showBoard(state, "확정", lastConfirmed);
  else if (state === "uncertain") showBoard(state, "확신이 부족해요", "확인 필요");
  else if (state === "idle") showBoard(state, "대기", "심판을 기다리는 중");
  else showBoard("judging", "신호를 보고 있어요", "판정 중");
}

// ---------- 상위 3개 ----------
function renderTop3(top3) {
  top3List.replaceChildren(...top3.map(({ label, prob }) => {
    const percent = `${Math.round(prob * 100)}%`;
    const bar = makeElement("div", "", "bar");
    const fill = makeElement("span");
    fill.style.width = percent;
    bar.append(fill);

    const row = makeElement("li");
    row.append(makeElement("span", signalNames[label] || label), bar, makeElement("span", percent, "number"));
    return row;
  }));
}

// ---------- 최근 판정 (맨 위가 가장 최근) ----------
function addHistory(ts, name) {
  const time = new Date(ts * 1000).toLocaleTimeString("ko-KR", { hour12: false });
  const row = makeElement("li");
  row.append(makeElement("span", time, "number"), makeElement("strong", name));
  historyList.prepend(row);
  if (historyList.children.length > HISTORY_LIMIT) historyList.lastElementChild.remove();
}

// ---------- 카메라와 버튼 ----------
function renderCamera({ running, camera_connected, message, fps, too_slow }) {
  startButton.disabled = running;
  cameraUrl.disabled = running;
  stopButton.disabled = !running;
  resetButton.disabled = !running;

  // 영상 주소는 연결되는 순간 한 번만 넣음 (매번 넣으면 영상이 계속 처음부터 다시 연결됨)
  if (camera_connected && videoImage.hidden) videoImage.src = `/video_feed?t=${Date.now()}`;
  if (!camera_connected) videoImage.removeAttribute("src");
  videoImage.hidden = !camera_connected;
  videoText.hidden = camera_connected;
  videoText.textContent = running
    ? "카메라에 연결하는 중입니다. 계속 안 되면 폰과 PC가 같은 Wi-Fi인지, IP Webcam 서버가 켜져 있는지 확인하세요."
    : "카메라 주소를 넣고 시작을 눌러 주세요";

  // 너무 느리면 판정을 시작할 수 없으므로 이유를 알려 줌
  fpsText.hidden = !camera_connected || !fps;
  fpsText.className = too_slow ? "slow" : "";
  fpsText.textContent = `초당 ${Math.round(fps)}장 처리` +
    (too_slow ? ". 너무 느려서 판정할 수 없어요. IP Webcam의 해상도와 화질을 낮춰 보세요." : "");
  if (message) showError(message);
}

function showError(text) {
  cameraError.textContent = text;
  cameraError.hidden = !text;
}

async function post(path, body = {}) {
  showError("");
  try {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) showError((await response.json()).detail);
    return response.ok;
  } catch {
    showError("서버에 연결할 수 없어요. 터미널에서 서버가 켜져 있는지 확인하세요.");
    return false;
  }
}

document.getElementById("camera").addEventListener("submit", async (event) => {
  event.preventDefault();      // 폼의 기본 동작(페이지 새로고침) 막기
  if (await post("/api/camera", { url: cameraUrl.value })) {
    localStorage.setItem("cameraUrl", cameraUrl.value);   // 다음에 다시 입력하지 않게 이 브라우저에만 저장
  }
});
stopButton.addEventListener("click", () => post("/api/stop"));
resetButton.addEventListener("click", async () => {
  if (await post("/api/reset")) historyList.replaceChildren();
});

// ---------- WebSocket ----------
function connect() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${protocol}://${location.host}/ws/result`);

  socket.addEventListener("open", () => {
    connection.textContent = "서버 연결됨";
    connection.className = "on";
  });

  socket.addEventListener("message", (event) => {
    const result = JSON.parse(event.data);
    if (result.confirmed) {
      lastConfirmed = result.confirmed.display;
      addHistory(result.ts, lastConfirmed);
    }
    renderCamera(result);
    renderBoard(result);
    renderTop3(result.top3);
  });

  // 서버가 꺼지거나 연결에 실패하면 둘 다 close가 불림
  socket.addEventListener("close", () => {
    connection.textContent = "연결 끊김, 다시 연결하는 중";
    connection.className = "";
    lastConfirmed = "";
    showBoard("offline", "서버에서 응답이 없어요", "연결 끊김");
    renderTop3([]);
    renderCamera({ running: false, camera_connected: false });
    setTimeout(connect, RECONNECT_MS);
  });
}

// ---------- 시작 ----------
async function start() {
  cameraUrl.value = localStorage.getItem("cameraUrl") || "";
  const signals = await (await fetch("/api/signals")).json();
  signalNames = Object.fromEntries(signals.map(({ label, name_ko }) => [label, name_ko]));

  connect();
}

start();
