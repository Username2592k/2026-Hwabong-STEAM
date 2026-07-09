from keras.models import Sequential
from keras.layers import MaxPooling2D, Conv2D, Flatten, Dense
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import random"""  """

def main():
    # 이미지 전처리
    image_sets_dict = {
        'cat' : r'data/animal_imageset/cat',
        'dog' : r'data/animal_imageset/dog'
    }

    x_train = []
    y_train = []

    for key, imageset_path in image_sets_dict.items():
        for i in range(4001, 4001+600):
            image = Image.open(f'{imageset_path}/{key}.{i}.jpg')
            image = image.resize((150, 150))
            image = np.array(image)

            x_train.append(image)
            y_train.append(0 if key == 'cat' else 1) # cat = 0 | dog = 1

    idx = list(range(len(y_train)))
    random.shuffle(idx)

    x_train = [x_train[i] for i in idx]
    y_train = [y_train[i] for i in idx]

    x_train = np.array(x_train).astype('float32') / 255.0
    y_train = np.array(y_train)

    # model 딥러닝
    model = Sequential()
    model.add(Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)))
    model.add(MaxPooling2D())
    model.add(Conv2D(64, (3,3), activation='relu'))
    model.add(MaxPooling2D())
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dense(1, activation='sigmoid')) # softmax는 안되나

    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.save("animal_model.keras")

    # hist = model.fit(x_train, y_train, epochs=10, batch_size=16)
    #
    # # 테스트
    # print("################################")
    #
    # indexes = [1, 301, 20, 5, 21]
    # for i in indexes:
    #     x_hat = x_train[i:i+1]
    #     y_hat = model.predict(x_hat)
    #
    #     pred_prob = y_hat[0][0]
    #     pred_class = 1 if pred_prob > 0.5 else 0
    #     pred_prob_percentage = (1 - abs(pred_class - pred_prob)) * 100
    #     print(f"정답: {y_train[i]}, 예측 결과: {pred_class}, 예측 확률: {pred_prob:.6%}") # prob : 그냥 가까운 값으로 감..
    #
    #     plt.figure()
    #     plt.imshow(x_train[i])
    #     plt.title('cat' if y_train[i] == 0 else 'dog')
    #     plt.show(block=False)
    #     plt.pause(1)
    #
    # # 정확도 & 오차
    # plt.figure()
    # plt.plot(range(len(hist.history['accuracy'])), hist.history['accuracy'])
    # plt.plot(range(len(hist.history['loss'])), hist.history['loss'])
    # plt.show(block=False)
    #
    # while True: plt.pause(1000)

if __name__ == "__main__":
    main()