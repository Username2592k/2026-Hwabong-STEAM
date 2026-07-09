from keras.utils import to_categorical
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense, Activation
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def main():
    # 모델 구하기
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    x_train = x_train.reshape(60000, 784).astype('float32') / 255.0
    x_test = x_test.reshape(10000, 784).astype('float32') / 255.0

    y_train = to_categorical(y_train)
    y_test = to_categorical(y_test)

    model = Sequential()
    model.add(Dense(units=64, input_dim=28*28, activation='relu'))
    model.add(Dense(units=10, activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer='sgd', metrics=['accuracy'])
    model.save("number_model.keras")

    # hist = model.fit(x_train, y_train, epochs=5, batch_size=32)
    #
    # # 테스트
    # index = 0
    #
    # x_hat = x_train[index:index+1]
    # y_hat = model.predict(x_hat)
    # pred_class = np.argmax(y_hat)
    # pred_prob = np.max(y_hat)
    #
    # print("################################")
    # print(f"예측 결과: {pred_class}, 예측 확률: {pred_prob*100}%")
    # plt.imshow(x_train[index].reshape(28, 28), cmap='gray')
    # plt.title(str(y_train[index]))
    # plt.show(block=False)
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