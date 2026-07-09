import tensorflow as tf
import os

# 1. 원하는 이미지 크기 및 하이퍼파라미터 설정
WIDTH = 160
HEIGHT = 120
BATCH_SIZE = 8
EPOCHS = 5


# 2. 공유해주신 Roboflow Object Detection TFRecord 사양에 맞춘 파싱 함수
def _parse_function(proto):
    feature_description = {
        'image/encoded': tf.io.FixedLenFeature([], tf.string),
        'image/object/bbox/ymin': tf.io.VarLenFeature(tf.float32),
        'image/object/bbox/xmin': tf.io.VarLenFeature(tf.float32),
        'image/object/bbox/ymax': tf.io.VarLenFeature(tf.float32),
        'image/object/bbox/xmax': tf.io.VarLenFeature(tf.float32),
    }
    parsed_features = tf.io.parse_single_example(proto, feature_description)

    # 🛠️ 변경: channels=3(RGB)에서 channels=1(Gray)로 변경
    image = tf.io.decode_jpeg(parsed_features['image/encoded'], channels=1)
    image = tf.image.resize(image, [HEIGHT, WIDTH])

    # tf.image.convert_image_dtype은 이미 0.0 ~ 1.0으로 자동 정규화를 해줍니다.
    # 중복 정규화를 방지하기 위해 / 255.0 제거 후 float32 변환을 명시적으로 처리합니다.
    image = tf.image.convert_image_dtype(image, tf.float32)

    # SparseTensor 데이터를 일반 Tensor로 변환하고 첫 번째 상자의 좌표만 가져옴
    ymin = tf.sparse.to_dense(parsed_features['image/object/bbox/ymin'])
    xmin = tf.sparse.to_dense(parsed_features['image/object/bbox/xmin'])
    ymax = tf.sparse.to_dense(parsed_features['image/object/bbox/ymax'])
    xmax = tf.sparse.to_dense(parsed_features['image/object/bbox/xmax'])

    # 만약 사진에 선(상자)이 없는 예외 상황을 대비한 안전장치
    bbox = tf.cond(
        tf.greater(tf.shape(ymin)[0], 0),
        lambda: tf.stack([ymin[0], xmin[0], ymax[0], xmax[0]], axis=-1),
        lambda: tf.constant([0.0, 0.0, 0.0, 0.0], dtype=tf.float32)
    )

    return image, bbox


# 3. 데이터셋 파이프라인
def load_dataset(tfrecord_path):
    dataset = tf.data.TFRecordDataset(tfrecord_path)
    dataset = dataset.map(_parse_function, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.shuffle(buffer_size=100).batch(BATCH_SIZE).prefetch(buffer_size=tf.data.AUTOTUNE)
    return dataset


# 4. 선의 사각형 좌표(4개 숫자)를 예측하는 가벼운 CNN 모델
# 🛠️ 변경: 마지막 채널 축을 3에서 1로 변경
def build_bbox_model(input_shape=(HEIGHT, WIDTH, 1)):
    inputs = tf.keras.Input(shape=input_shape)

    x = tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    x = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(64, activation='relu')(x)

    # 출력층: 회귀(Regression) 문제이므로 활성화 함수 없이 4개의 좌표(ymin, xmin, ymax, xmax) 출력
    outputs = tf.keras.layers.Dense(4, activation='sigmoid')(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    return model


# --- 메인 실행 흐름 ---
if __name__ == "__main__":
    tfrecord_path = "../data/simple_road_imageset/train/line.tfrecord"

    if os.path.exists(tfrecord_path):
        print("Object Detection 데이터셋 로드 중 (흑백 모드)...")
        train_dataset = load_dataset(tfrecord_path)

        print("모델 생성 중...")
        model = build_bbox_model()
        # 상자 좌표 오차를 줄이기 위해 mse(평균제곱오차) 손실함수 사용
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])

        print("학습 시작...")
        model.fit(train_dataset, epochs=EPOCHS)

        # 모델 저장
        save_path = "line_bbox_model_gray.keras"
        model.save(save_path)
        print(f"학습 완료! 모델이 '{save_path}'에 성공적으로 저장되었습니다.")
    else:
        print(f"에러: {tfrecord_path} 파일을 찾을 수 없습니다.")