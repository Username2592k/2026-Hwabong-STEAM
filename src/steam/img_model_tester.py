import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# ==========================================
# 0. Keras 모델 로드
# ==========================================
# 저장된 모델 경로 지정
model = load_model('line_bbox_model_gray.keras')


# ==========================================
# 1. 제어 및 함수화 관련 핵심 함수
# ==========================================
def fit_line_and_control(mask, image_shape, look_ahead_ratio=0.7, Kp=0.08):
    """마스크 이미지를 2차 함수로 피팅하고 조향각을 계산합니다."""
    h, w = image_shape

    # Grayscale 마스크에서 검정색 선(픽셀 값 < 128) 좌표 추출
    # (모델이 선을 흰색(255)으로 반환한다면 mask > 128 로 변경하세요)
    y_indices, x_indices = np.where(mask < 128)

    # 1. 예외 처리: 선이 거의 감지되지 않은 경우
    if len(y_indices) < 100:
        print("[경고] 선을 찾을 수 없습니다.")
        return 0.0, 0.0, None

    # 2. 2차 다항식 피팅: x = a*y^2 + b*y + c
    poly_fit = np.polyfit(y_indices, x_indices, deg=2)

    # 3. 목표 지점(Look-ahead) 설정 및 x 좌표 계산
    target_y = h * look_ahead_ratio
    target_x = np.polyval(poly_fit, target_y)

    # 4. 조향 오차 계산 (이미지 중앙 기준)
    center_x = w / 2.0
    error_x = target_x - center_x

    # 5. P-제어를 통한 조향각 계산 (-30도 ~ 30도 제한)
    steering_angle = np.clip(error_x * Kp, -30.0, 30.0)

    # 6. 곡률(Curvature) 계산 (2차항 계수 a 사용)
    curvature = poly_fit[0]

    return steering_angle, curvature, poly_fit


def get_recommended_speed(curvature, base_speed=50, min_speed=15):
    """곡률(a)에 따라 차량 속도를 가변 조절합니다."""
    curve_factor = abs(curvature) * 10000
    target_speed = base_speed - curve_factor
    return max(min_speed, int(target_speed))


# ==========================================
# 2. 단일 이미지 처리 및 결과 출력 함수
# ==========================================
def process_single_image(image_path, model):
    # [단계 1] 이미지 읽기 (Grayscale)
    # cv2.IMREAD_GRAYSCALE로 읽으면 바로 1채널로 들어옵니다.
    frame_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if frame_gray is None:
        print(f"이미지를 불러올 수 없습니다: {image_path}")
        return

    h, w = frame_gray.shape

    # [단계 2] Keras 모델 입력 전처리 (1, H, W, 1)
    input_array = frame_gray.astype(np.float32) / 255.0  # 정규화 (0~1)
    input_tensor = np.expand_dims(input_array, axis=(0, -1))

    # [단계 3] Segmentation 모델 추론
    output_mask = model(input_tensor, training=False).numpy()
    mask = (np.squeeze(output_mask) * 255).astype(np.uint8)

    # [단계 4] 마스크 기반 함수화 & 조향각 계산
    steering_angle, curvature, poly_fit = fit_line_and_control(mask, (h, w))

    # [단계 5] 곡률 기반 속도 계산
    speed = get_recommended_speed(curvature)

    # [단계 6] 시각화 (원본 이미지 위에 선과 명령 표시)
    vis_img = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)

    if poly_fit is not None:
        plot_y = np.linspace(0, h - 1, h)
        plot_x = np.polyval(poly_fit, plot_y)

        # 피팅된 곡선 그리기 (초록색)
        pts = np.array([np.transpose(np.vstack([plot_x, plot_y]))], dtype=np.int32)
        cv2.polylines(vis_img, pts, isClosed=False, color=(0, 255, 0), thickness=3)

        # 목표 지점 표시 (빨간색 점)
        target_y = int(h * 0.7)
        target_x = int(np.polyval(poly_fit, target_y))
        cv2.circle(vis_img, (target_x, target_y), 7, (0, 0, 255), -1)

    return steering_angle, speed, mask, vis_img


# ==========================================
# 3. 실행 예시
# ==========================================
# 테스트할 이미지 파일 경로 지정 후 실행
if __name__ == "__main__":
    steering_angle, speed, mask, vis_img = process_single_image("test_lane_image.png", model)

    # 화면에 텍스트 출력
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
    print(f"이미지: {image_path}")
    print(f"생성된 조향각(Steering Angle): {steering_angle:.2f}°")
    print(f"추천 속도(Speed): {speed}")
    print("====================================")

    # 이미지 출력 (아무 키나 누르면 창이 닫힘)
    cv2.imshow("Segmentation Mask", mask)
    cv2.imshow("Result Image", vis_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()