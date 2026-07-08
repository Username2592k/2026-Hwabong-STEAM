from keras.models import *
from keras.layers import *
import cv2
import glob
import os
import numpy as np
import matplotlib.pyplot as plt

# 세팅
INPUT_WIDTH = 640
INPUT_HEIGHT = 480
channels = 3
kernel = 3
filter_size = 64
pad = 1
pool_size = 2

RAW_TRAIN_IMAGESET_PATH = r'data/road_imageset/raw_view/train_imageset'
RAW_TRAIN_ANNOTSET_PATH = r'data/road_imageset/raw_view/train_annotset'
RAW_TEST_IMAGESET_PATH = r'data/road_imageset/raw_view/test_imageset'
RAW_TEST_ANNOTSET_PATH = r'data/road_imageset/raw_view/test_annotset'

BIRD_TRAIN_IMAGESET_PATH = r'data/road_imageset/bird_view/train_imageset'
BIRD_TRAIN_ANNOTSET_PATH = r'data/road_imageset/bird_view/train_annotset'
BIRD_TEST_IMAGESET_PATH = r'data/road_imageset/bird_view/test_imageset'
BIRD_TEST_ANNOTSET_PATH = r'data/road_imageset/bird_view/test_annotset'

# 일반 이미지를 버드-뷰 이미지로 변환
def raw2bird_view():
    for raw_folder, bird_folder in [
        (RAW_TRAIN_IMAGESET_PATH, BIRD_TRAIN_IMAGESET_PATH),
        (RAW_TRAIN_ANNOTSET_PATH, BIRD_TRAIN_ANNOTSET_PATH),
        (RAW_TEST_IMAGESET_PATH, BIRD_TEST_IMAGESET_PATH),
        (RAW_TEST_ANNOTSET_PATH, BIRD_TEST_ANNOTSET_PATH)
    ]:
        for img_path in glob.glob(f"./{raw_folder}/*.png"):
            raw_img = cv2.imread(img_path)
            height, width = raw_img.shape[:2]
            img_size = (width, height)

            src = np.float32([
                [width * 0.45, height * 0.64],  # 좌상 (예: 1280기준 약 576, 720기준 약 460)
                [width * 0.55, height * 0.64],  # 우상 (예: 1280기준 약 704, 720기준 약 460)
                [width * 0.85, height * 0.94],  # 우하 (예: 1280기준 약 1088, 720기준 약 676)
                [width * 0.15, height * 0.94]  # 좌하 (예: 1280기준 약 192, 720기준 약 676)
            ])

            # 2. 비율 기반 직사각형 지점 설정 (버드아이 뷰로 펼쳐질 영역)
            # 좌우에 약간의 여백(가로폭의 20%)을 두고 꽉 차게 펼칩니다.
            offset_x = width * 0.20
            dst = np.float32([
                [offset_x, 0],  # 좌상
                [width - offset_x, 0],  # 우상
                [width - offset_x, height],  # 우하
                [offset_x, height]  # 좌하
            ])

            M = cv2.getPerspectiveTransform(src, dst)
            bird_img = cv2.warpPerspective(raw_img, M, img_size)

            img_name = os.path.splitext(os.path.basename(img_path))[0]
            file_path = f"./{bird_folder}/{img_name}"
            cv2.imwrite(file_path, bird_img)

# 이미지 셋을 메모리로 이동
def ready_imageset():
    x_train = []
    y_train = []
    x_test = []
    y_test = []

    for folder_path in [
        BIRD_TRAIN_IMAGESET_PATH,
        BIRD_TRAIN_ANNOTSET_PATH,
        BIRD_TEST_IMAGESET_PATH,
        BIRD_TEST_ANNOTSET_PATH
    ]:
        for image_path in glob.glob(f"{folder_path}/*.png"):
            if folder_path in [
                BIRD_TRAIN_ANNOTSET_PATH,
                BIRD_TEST_ANNOTSET_PATH
            ]:
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                image = cv2.resize(image, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_NEAREST)
            else:
                image = cv2.imread(image_path)
                image = cv2.resize(image, (INPUT_WIDTH, INPUT_HEIGHT))

            if folder_path == BIRD_TRAIN_IMAGESET_PATH: x_train.append(image)
            elif folder_path == BIRD_TRAIN_ANNOTSET_PATH: y_train.append(image)
            elif folder_path == BIRD_TEST_IMAGESET_PATH: x_test.append(image)
            elif folder_path == BIRD_TEST_ANNOTSET_PATH: y_test.append(image)

    x_train = np.array(x_train, dtype=np.float32) / 255.0
    y_train = np.array(y_train, dtype=np.uint8)
    x_test = np.array(x_test, dtype=np.float32) / 255.0
    y_test = np.array(y_test, dtype=np.uint8)

    return x_train, y_train, x_test, y_test

# 엔코더
def encoder():
    img_input = Input(shape=(INPUT_HEIGHT, INPUT_WIDTH, channels))

    x = img_input
    levels = []

    x = (ZeroPadding2D((pad, pad)))(x)
    x = (Conv2D(filter_size, (kernel, kernel), padding='valid'))(x)
    x = (BatchNormalization())(x)
    x = (Activation('relu'))(x)
    x = (MaxPooling2D((pool_size, pool_size)))(x)
    levels.append(x)

    x = (ZeroPadding2D((pad, pad)))(x)
    x = (Conv2D(128, (kernel, kernel), padding='valid'))(x)
    x = (BatchNormalization())(x)
    x = (Activation('relu'))(x)
    x = (MaxPooling2D((pool_size, pool_size) ))(x)
    levels.append(x)

    for _ in range(3):
        x = (ZeroPadding2D((pad, pad) ))(x)
        x = (Conv2D(256, (kernel, kernel), padding='valid'))(x)
        x = (BatchNormalization())(x)
        x = (Activation('relu'))(x)
        x = (MaxPooling2D((pool_size, pool_size)))(x)
        levels.append(x)

    return img_input, levels

# 디코더
def decoder(levels):
    o = levels[-1]

    o = UpSampling2D((2, 2))(o)
    o = Concatenate()([o, levels[-2]])
    o = Conv2D(256, (3, 3), padding="same", activation="relu")(o)

    o = UpSampling2D((2, 2))(o)
    o = Concatenate()([o, levels[-3]])
    o = Conv2D(256, (3, 3), padding="same", activation="relu")(o)

    o = UpSampling2D((2, 2))(o)
    o = Concatenate()([o, levels[-4]])
    o = Conv2D(128, (3, 3), padding="same", activation="relu")(o)

    o = UpSampling2D((2, 2))(o)
    o = Concatenate()([o, levels[-5]])
    o = Conv2D(64, (3, 3), padding="same", activation="relu")(o)

    o = UpSampling2D((2, 2))(o)
    o = Conv2D(12, (1, 1), activation="softmax")(o)

    return o

def test(model, x_train, y_train, x_test, y_test, hist):
    global INPUT_WIDTH, INPUT_HEIGHT

    # 테스트
    index = 3

    x_hat = x_train[index:index+1]
    y_hat = model.predict(x_hat)

    pred = y_hat
    mask = np.argmax(pred[0], axis=-1)

    print("################################")
    plt.figure()
    plt.imshow(x_train[index])
    plt.show(block=False)
    plt.pause(1)
    plt.figure()
    plt.imshow(mask)
    plt.show(block=False)
    plt.pause(1)
    plt.figure()
    plt.imshow(y_train[index])
    plt.show(block=False)
    plt.pause(1)

    # 정확도 & 오차
    plt.figure()
    plt.plot(range(len(hist.history['accuracy'])), hist.history['accuracy'])
    plt.plot(range(len(hist.history['loss'])), hist.history['loss'])
    plt.xticks(range(0, len(hist.history['loss']), 2))
    plt.show(block=False)

    while True: plt.pause(1000)

def create_model():
    raw2bird_view()
    x_train, y_train, x_test, y_test = ready_imageset()

    img_input, levels = encoder()
    o = decoder(levels)

    model = Model(img_input, o)
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    hist = model.fit(x_train, y_train, epochs=20, batch_size=2)

    model.summary()

    test(model, x_train, y_train, x_test, y_test, hist)

if __name__ == "__main__":
    create_model()