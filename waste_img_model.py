import os
from keras.models import *
from keras.layers import *
import glob
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# 세팅
INPUT_HEIGHT = 1024
INPUT_WIDTH = 1024
CHANNELS = 3
KERNEL = 3
FILTER_SIZE = 64
POOL_SIZE = 2

train_imageset_path = r'data/segmentation_imageset/waste/train'
test_imageset_path = r'data/segmentation_imageset/waste/val'
input_type_list = ['food_waste', 'leaf_waste', 'paper_waste', 'ewaste', 'metal_cans', 'plastic_bags', 'plastic_bottles']

def get_image_set():
    x_train = []
    y_train = []
    x_test = []
    y_test = []

    for folder_path in [train_imageset_path, test_imageset_path]:
        for _ in os.listdir(folder_path):
            for detail_folder_path in os.listdir(os.path.join(folder_path, _)):
                for image_path in glob.glob(f"{folder_path}/{_}/{detail_folder_path}/*.jpg"):
                    image = Image.open(image_path)
                    data_image = Image.new("RGB", (INPUT_WIDTH, INPUT_HEIGHT), (0, 0, 0))

                    x_pos = (INPUT_WIDTH - image.width) // 2
                    y_pos = (INPUT_HEIGHT - image.height) // 2
                    data_image.paste(image, (x_pos,y_pos))

                    x_data = data_image
                    y_data = input_type_list.index(detail_folder_path)  # 폴더 이름을 정수로 변환

                    if folder_path == train_imageset_path:
                        x_train.append(x_data)
                        y_train.append(y_data)
                    else:
                        x_test.append(x_data)
                        y_test.append(y_data)

    x_train = np.array(x_train, dtype=np.float32) / 255.0
    y_train = np.array(y_train, dtype=np.uint8)
    x_test = np.array(x_test, dtype=np.float32) / 255.0
    y_test = np.array(y_test, dtype=np.uint8)

    return x_train, y_train, x_test, y_test

def encoder(): # 엔코더
    img_input = Input(shape=(INPUT_HEIGHT, INPUT_WIDTH, CHANNELS))

    x = img_input
    levels = []

    x = (Conv2D(FILTER_SIZE, (KERNEL, KERNEL), padding='same'))(x)
    x = (BatchNormalization())(x)
    x = (Activation('relu'))(x)
    x = (MaxPooling2D((POOL_SIZE, POOL_SIZE)))(x)
    levels.append(x)

    x = (Conv2D(128, (KERNEL, KERNEL), padding='same'))(x)
    x = (BatchNormalization())(x)
    x = (Activation('relu'))(x)
    x = (MaxPooling2D((POOL_SIZE, POOL_SIZE)))(x)
    levels.append(x)

    for _ in range(3):
        x = (Conv2D(256, (KERNEL, KERNEL), padding='same'))(x)
        x = (BatchNormalization())(x)
        x = (Activation('relu'))(x)
        x = (MaxPooling2D((POOL_SIZE, POOL_SIZE)))(x)
        levels.append(x)

    return img_input, levels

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
    o = Conv2D(len(input_type_list), (1, 1), activation="softmax")(o)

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

def main():
    x_train, y_train, x_test, y_test = get_image_set()

    img_input, levels = encoder()
    o = decoder(levels)

    model = Model(img_input, o)
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    hist = model.fit(x_train, y_train, epochs=20, batch_size=2)

    model.summary()

    test(model, x_train, y_train, x_test, y_test, hist)

if __name__ == "__main__":
    main()