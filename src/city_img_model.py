from h5py.h5pl import append
from keras.models import *
from keras.layers import *
import cv2
import glob
import numpy as np
import matplotlib.pyplot as plt

# 세팅
INPUT_HEIGHT = 256
INPUT_WIDTH = 256
channels = 3
kernel = 3
filter_size = 64
pad = 1
pool_size = 2

train_imageset_path = r'data/segmentation_imageset/city/images_prepped_train'
train_annotset_path = r'data/segmentation_imageset/city/annotations_prepped_train'

test_imageset_path = r'data/segmentation_imageset/city/images_prepped_test'
test_annotset_path = r'data/segmentation_imageset/city/annotations_prepped_test'

def get_image_set():
    x_train = []
    y_train = []
    x_test = []
    y_test = []

    for folder_path in [train_imageset_path, train_annotset_path, test_imageset_path, test_annotset_path]:
        for image_path in glob.glob(f"{folder_path}/*.png"):
            if folder_path in [train_annotset_path, test_annotset_path]:
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                image = cv2.resize(image, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_NEAREST)
            else:
                image = cv2.imread(image_path)
                image = cv2.resize(image, (INPUT_WIDTH, INPUT_HEIGHT))

            if folder_path == train_imageset_path: x_train.append(image)
            elif folder_path == train_annotset_path: y_train.append(image)
            elif folder_path == test_imageset_path: x_test.append(image)
            elif folder_path == test_annotset_path: y_test.append(image)

    x_train = np.array(x_train, dtype=np.float32) / 255.0
    y_train = np.array(y_train, dtype=np.uint8)
    x_test = np.array(x_test, dtype=np.float32) / 255.0
    y_test = np.array(y_test, dtype=np.uint8)

    return x_train, y_train, x_test, y_test

def encoder(): # 엔코더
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