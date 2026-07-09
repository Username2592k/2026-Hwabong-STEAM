import asyncio
import json
import os
import cv2
import numpy as np
from datetime import datetime
from PIL import Image
import websockets
from websockets.server import serve
from img_model_tester import process_single_image

# 임시 메모리 데이터 저장소 (실제 서비스에서는 DB를 사용합니다)
data_list = []
recent_data = {"steering_angle": -1, "speed": -1}

HOST = "0.0.0.0"
PORT = 5000

IMG_WIDTH = 320
IMG_HEIGHT = 240
IMG_DIR = "taken_img"
MODEL_PATH = "line_bbox_model_gray.keras"

def decode_rgb565_to_png(binary_image: bytes) -> Image:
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
    return img

def decode_grayscale_to_png(binary_image: bytes) -> Image:
    os.makedirs(IMG_DIR, exist_ok=True)

    raw_data = np.frombuffer(binary_image, dtype=np.uint8)

    expected_size = IMG_HEIGHT * IMG_WIDTH
    if raw_data.size != expected_size:
        raise ValueError(
            f"Unexpected buffer size: got {raw_data.size} bytes, "
            f"expected {expected_size} (IMG_HEIGHT * IMG_WIDTH) for grayscale image"
        )

    gray = raw_data.reshape(IMG_HEIGHT, IMG_WIDTH)

    img = Image.fromarray(gray, mode="L")
    return img

# 바이너리 처리
async def handle_upload(websocket, binary_image: bytes):
    if not binary_image:
        await websocket.send(json.dumps({"error": "Missing image_data"}))
        return

    data_list.append(binary_image)
    print(f"[WRITE] 데이터 수신 성공! Length: {len(binary_image)}")

    expected_len = IMG_WIDTH * IMG_HEIGHT
    if len(binary_image) != expected_len:
        print(f"[WRITE] 예상 크기: {expected_len}, 실제 크기: {len(binary_image)}")

    try:
        filepath = decode_grayscale_to_png(binary_image)
        print(f"이미지 저장 완료: {filepath}")
        await websocket.send(filepath)

        steering_angle, speed, mask, vis_img = process_single_image(filepath, MODEL_PATH)
        recent_data["steering_angle"] = steering_angle
        recent_data["speed"] = speed

        # 모델 돌림
        cv2.putText(
            vis_img,
            f"Steer: {steering_angle:.1f} deg | Speed: {speed}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        # 결과 터미널 출력
        print("====================================")
        print(f"이미지: {filepath}")
        print(f"생성된 조향각(Steering Angle): {steering_angle:.2f}°")
        print(f"추천 속도(Speed): {speed}")
        print("====================================")

        # 이미지 출력 (아무 키나 누르면 창이 닫힘)
        cv2.imshow("Segmentation Mask", mask)
        cv2.imshow("Result Image", vis_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    except Exception as e:
        print(f"[오류] RGB565 디코딩 실패: {e}")
        print("팁: 아두이노 해상도 설정과 파이썬의 WIDTH, HEIGHT 값이 일치하는지 확인하세요.")
        await websocket.send(str(len(data_list)))

# 텍스트 처리
async def handle_read(websocket, message: str):
    """
    아두이노가 보낸 텍스트(JSON) READ 요청을 처리
    기대 형식: {"action": "read", "channel_id": "2005329", "field_number": "1"}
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

    print(f"[READ] 데이터 요청 수신! channel_id: {channel_id}, field_number: {field_number}")

    # 바이너리 이미지 원본은 JSON에 담을 수 없으므로 길이(byte 수)만 전달
    feeds = {"steering_angle": recent_data["steering_angle"], "speed": recent_data["speed"]}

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