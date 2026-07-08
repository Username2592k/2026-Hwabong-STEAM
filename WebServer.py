import asyncio
import json
import os
import numpy as np
from datetime import datetime
from PIL import Image
import websockets
from websockets.server import serve

# 임시 메모리 데이터 저장소 (실제 서비스에서는 DB를 사용합니다)
channel_data = {
    "1": []  # field1의 데이터를 저장할 리스트
}

HOST = "0.0.0.0"
PORT = 5000

IMG_WIDTH = 320
IMG_HEIGHT = 240
IMG_DIR = "taken_img"

def decode_rgb565_to_png(binary_image: bytes) -> Image:
    """
    RGB565(빅엔디안, ESP32-CAM 포맷) 바이너리를 PNG로 변환/저장
    """
    os.makedirs(IMG_DIR, exist_ok=True)

    raw_data = np.frombuffer(binary_image, dtype=np.uint8)
    pixels = raw_data.reshape(-1, 2)

    # ESP32-CAM은 빅엔디안 (byte0가 상위바이트)
    rgb565 = (pixels[:, 0].astype(np.uint16) << 8) | pixels[:, 1].astype(np.uint16)

    r = (rgb565 >> 11) & 0x1F
    g = (rgb565 >> 5) & 0x3F
    b = rgb565 & 0x1F

    # uint16 상태에서 곱셈해야 오버플로우가 안 남
    r = (r.astype(np.uint16) * 255 // 31).astype(np.uint8)
    g = (g.astype(np.uint16) * 255 // 63).astype(np.uint8)
    b = (b.astype(np.uint16) * 255 // 31).astype(np.uint8)

    rgb_image = np.stack([r, g, b], axis=-1).reshape(IMG_HEIGHT, IMG_WIDTH, 3)
    img = Image.fromarray(rgb_image, mode="RGB")

def decode_grayscale_to_png(binary_image: bytes) -> Image:
    """
    Grayscale(1 byte per pixel) 바이너리를 PNG로 변환/저장
    """
    os.makedirs(IMG_DIR, exist_ok=True)

    raw_data = np.frombuffer(binary_image, dtype=np.uint8)
    gray_image = raw_data.reshape(IMG_HEIGHT, IMG_WIDTH)  # 1채널이므로 바로 reshape

    img = Image.fromarray(gray_image, mode="L")

async def handle_upload(websocket, binary_image: bytes):
    """
    아두이노가 보낸 바이너리(WebSocket binary frame) 이미지를 처리
    """
    if not binary_image:
        await websocket.send(json.dumps({"error": "Missing image_data"}))
        return

    channel_data["1"].append(binary_image)
    print(f"[WRITE] 데이터 수신 성공! Length: {len(binary_image)}")

    expected_len = IMG_WIDTH * IMG_HEIGHT
    if len(binary_image) != expected_len:
        print(f"[경고] 예상 크기({expected_len})와 실제 크기({len(binary_image)})가 다릅니다.")

    try:
        img = decode_grayscale_to_png(binary_image)
        await websocket.send(filepath)
    except Exception as e:
        print(f"[오류] RGB565 디코딩 실패: {e}")
        print("팁: 아두이노 해상도 설정과 파이썬의 WIDTH, HEIGHT 값이 일치하는지 확인하세요.")
        await websocket.send(str(len(channel_data["1"])))

async def handle_read(websocket, message: str):
    """
    아두이노가 보낸 텍스트(JSON) READ 요청을 처리
    기대 형식: {"action": "read", "channel_id": "2005329", "field_number": "1", "results": 3}
    """
    try:
        req = json.loads(message)
    except json.JSONDecodeError:
        await websocket.send(json.dumps({"error": "invalid json"}))
        return

    if req.get("action") != "read":
        await websocket.send(json.dumps({"error": "unknown action"}))
        return

    channel_id = str(req.get("channel_id", "0"))
    field_number = str(req.get("field_number", "1"))
    results_count = int(req.get("results", 1))

    print(f"[READ] 데이터 요청 수신! channel_id: {channel_id}, field_number: {field_number}, 요청 개수: {results_count}")

    if field_number in channel_data:
        recent_data = channel_data[field_number][-results_count:]
    else:
        recent_data = []

    # 바이너리 이미지 원본은 JSON에 담을 수 없으므로 길이(byte 수)만 전달
    feeds = [{"field" + field_number: len(val)} for val in recent_data]

    response_json = {
        "channel": {
            "id": int(channel_id),
            "name": "Local WebSocket Server"
        },
        "feeds": feeds
    }

    await websocket.send(json.dumps(response_json))

async def handler(websocket):
    print("[연결] 클라이언트 접속:", websocket.remote_address)
    try:
        async for message in websocket:
            if isinstance(message, bytes):
                await handle_upload(websocket, message)
            else:
                await handle_read(websocket, message)
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        print("[연결 종료] 클라이언트 접속 해제:", websocket.remote_address)

async def main():
    async with serve(handler, HOST, PORT, max_size=2 * 1024 * 1024):
        print("WebSocket 서버 실행 중... ws://0.0.0.0:5000")
        await asyncio.Future()  # 계속 실행


if __name__ == "__main__":
    asyncio.run(main())