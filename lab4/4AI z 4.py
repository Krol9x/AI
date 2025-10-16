# -*- coding: utf-8 -*-
"""
Created on Sun Dec 29 22:27:26 2024

@author: huber
"""

import numpy as np
import matplotlib.pyplot as plt

digit_7 = np.array([
    [1, 1, 1],
    [0, 0, 1],
    [0, 0, 1],
    [0, 0, 1]
]).flatten()

digit_0 = np.array([
    [1, 1, 1],
    [1, 0, 1],
    [1, 0, 1],
    [1, 1, 1]
]).flatten()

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


data = [
    (digit_7, [1, 0]),  # Cyfra 7 -> Neuron 1: 1, Neuron 2: 0
    (digit_0, [0, 1]),  # Cyfra 0 -> Neuron 1: 0, Neuron 2: 1
    (digit_1, [0, 0]),  # Cyfra 1 -> Neuron 1: 0, Neuron 2: 0
    (digit_4, [1, 1])   # Cyfra 4 -> Neuron 1: 1, Neuron 2: 1
]


def unipolar_activation(x):
    return 1 if x > 0 else 0


def train_perceptron(data, output_index, learning_rate=0.1, epochs=100):
    input_size = len(data[0][0])
    w = np.random.randn(input_size)
    b = np.random.randn()
    errors = []

    for epoch in range(epochs):
        total_error = 0
        for x, d in data:
            y = unipolar_activation(np.dot(w, x) + b)
            error = d[output_index] - y               
            total_error += error**2                  
           
            w += learning_rate * error * x
            b += learning_rate * error
        errors.append(total_error)

    return w, b, errors


weights_1, bias_1, errors_1 = train_perceptron(data, output_index=0)
weights_2, bias_2, errors_2 = train_perceptron(data, output_index=1)


def classify(image, weights, bias):
    return unipolar_activation(np.dot(weights, image) + bias)


print("\nTesty klasyfikacji:")
for digit, label in zip([digit_7, digit_0, digit_1, digit_4], ["7", "0", "1", "4"]):
    output_1 = classify(digit, weights_1, bias_1)
    output_2 = classify(digit, weights_2, bias_2)
    print(f"Cyfra {label} -> Wyjścia: Neuron 1: {output_1}, Neuron 2: {output_2}")


plt.plot(errors_1, label="Neuron 1")
plt.plot(errors_2, label="Neuron 2")
plt.title("Zmiany błędu w czasie nauki")
plt.xlabel("Epoki")
plt.ylabel("Błąd sumaryczny")
plt.legend()
plt.grid()
plt.show()
