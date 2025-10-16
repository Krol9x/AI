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
    (digit_1, 1),
    (digit_4, -1)  
])


def perceptron_train(data, learning_rate=0.1, epochs=100):
    input_size = data[0][0].shape[0]
    w = np.zeros(input_size)
    b = 0

    for epoch in range(epochs):
        for x, d in data:
            y = np.sign(np.dot(w, x) + b)
            if y != d:
                w += learning_rate * d * x
                b += learning_rate * d

    return w, b


weights, bias = perceptron_train(data)


def classify(image, weights, bias):
    result = np.dot(weights, image) + bias
    return 1 if result > 0 else -1

# Testowanie
test_digit_1 = digit_1 
test_digit_4 = digit_4 

print("\nTesty klasyfikacji:")
print(f"Cyfra 1 -> Klasa: {classify(test_digit_1, weights, bias)} (Oczekiwano: 1)")
print(f"Cyfra 4 -> Klasa: {classify(test_digit_4, weights, bias)} (Oczekiwano: -1)")

plt.imshow(weights.reshape(4, 3), cmap='coolwarm')
plt.colorbar()
plt.title("Wagi wyuczone przez perceptron")
plt.show()
