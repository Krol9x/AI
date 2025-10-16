# -*- coding: utf-8 -*-
"""
Created on Sun Dec 29 22:19:11 2024

@author: huber
"""

import numpy as np
import matplotlib.pyplot as plt


digit_1 = np.array([
    [0, 0, 1],
    [0, 0, 1],
    [0, 0, 1],
    [0, 0, 1]
]).flatten()

digit_4 = np.array([
    [1, 0, 1],
    [1, 1, 1],
    [0, 0, 1],
    [0, 0, 1]
]).flatten()


data = np.array([
    (digit_1, 1),  # Obraz 1 -> klasa 1
    (digit_4, -1)  # Obraz 4 -> klasa -1
])

def perceptron_train(data, learning_rate=0.1, epochs=100):
    input_size = data[0][0].shape[0]
    w = np.zeros(input_size)
    b = 0

    for epoch in range(epochs):
        for x, d in data:
            y = np.sign(np.dot(w, x) + b)  # Obliczenie wyjścia
            if y != d:
                w += learning_rate * d * x
                b += learning_rate * d

    return w, b


weights, bias = perceptron_train(data)


def classify(image, weights, bias):
    result = np.dot(weights, image) + bias
    return 1 if result > 0 else -1


test_matrix_1 = np.array([
    [1, 1, 1],
    [1, 1, 1],
    [0, 0, 1],
    [0, 0, 1]
]).flatten()

test_matrix_2 = np.array([
    [0, 0, 1],
    [0, 0, 1],
    [0, 1, 1],
    [0, 0, 1]
]).flatten()


print("\nTesty klasyfikacji nowych macierzy:")
print(f"Macierz 1 -> Klasa: {classify(test_matrix_1, weights, bias)}")
print(f"Macierz 2 -> Klasa: {classify(test_matrix_2, weights, bias)}")


plt.imshow(weights.reshape(4, 3), cmap='coolwarm')
plt.colorbar()
plt.title("Wagi wyuczone przez perceptron")
plt.show()
