import tensorflow as tf
import cv2
import numpy as np

# 1. 아까 설정한 이미지 크기 변수 (동일하게 맞춰야 합니다)
WIDTH = 320
HEIGHT = 240

# 2. 저장했던 Keras 모델 불러오기
model_path = "line_bbox_model.keras"
try:
    model = tf.keras.models.load_model(model_path)
    print(f" 성공: '{model_path}' 모델을 로드했습니다.")
except Exception as e:
    print(f"❌ 실패: 모델을 불러오지 못했습니다. 파일명을 확인해주세요. 에러: {e}")
    exit()

# 3. 카메라 또는 영상 소스 선택
# '0'은 컴퓨터 기본 웹캠입니다. 만약 동영상 파일로 테스트하려면 "video.mp4" 처럼 파일 경로를 넣으세요.
cap = cv2.VideoCapture(0)

print("--- 실시간 선 감지 테스트 시작 (종료하려면 'q' 키를 누르세요) ---")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("영상을 가져올 수 없습니다.")
        break

    # OpenCV는 기본적으로 BGR 순서이므로, 모델 학습에 쓰인 RGB 순서로 변경합니다.
    rgb_frame = cv2.cvtColor(frame, cv2.IMREAD_GRAYSCALE)

    # 원본 해상도 기억해두기 (나중에 화면에 사각형을 그릴 때 필요합니다)
    orig_h, orig_w, _ = frame.shape

    # [요청 반영] 모델 입력 크기(WIDTH, HEIGHT)에 맞게 프레임 리사이즈 및 정규화
    input_img = cv2.resize(rgb_frame, (WIDTH, HEIGHT))
    input_img = input_img.astype(np.float32) / 255.0
    input_img = np.expand_dims(input_img, axis=0)  # (1, HEIGHT, WIDTH, 3) 형태로 배치 차원 추가

    # 4. 모델 예측 실행
    predictions = model.predict(input_img, verbose=0)
    # 모델이 출력한 0.0 ~ 1.0 사이의 비율 좌표 가져오기
    ymin, xmin, ymax, xmax = predictions[0]

    # 5. 비율 좌표를 현재 화면의 진짜 픽셀 크기로 변환
    start_point = (int(xmin * orig_w), int(ymin * orig_h))
    end_point = (int(xmax * orig_w), int(ymax * orig_h))

    # 6. 화면에 결과 그리기 (초록색 사각형, 두께 3)
    color = (0, 255, 0)  # BGR 순서 (초록색)
    thickness = 3
    cv2.rectangle(frame, start_point, end_point, color, thickness)

    # 상단에 'Line Detected' 텍스트 표시
    cv2.putText(frame, "Line Detected", (start_point[0], max(20, start_point[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # 화면 띄우기
    cv2.imshow("Line Follower Model Test", frame)

    # 'q' 키를 누르면 종료
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 종료 후 메모리 해제
cap.release()
cv2.destroyAllWindows()
print("테스트가 종료되었습니다.")