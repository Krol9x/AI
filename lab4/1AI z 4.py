
import numpy as np
import matplotlib.pyplot as plt


data = np.array([
    [2, 1, 1],
    [2, 2, 1],
    [0, 6, 1],
    [-2, 10, -1],
    [-2, 0, -1],
    [0, 0, -1],
    [4, -20, -1]
])


def perceptron_train(data, epochs=100, learning_rate=1.0):
    
    w = np.zeros(2)
    b = 0
    
    for epoch in range(epochs):
        for x1, x2, d in data:
            x = np.array([x1, x2])
          
            y = np.sign(np.dot(w, x) + b)
            
            if y != d:
                w += learning_rate * d * x
                b += learning_rate * d
    
    return w, b


weights, bias = perceptron_train(data)


print(f"Równanie prostej decyzyjnej: {weights[0]} * x1 + {weights[1]} * x2 + {bias} = 0")


for x1, x2, d in data:
    color = 'blue' if d == 1 else 'red'
    plt.scatter(x1, x2, color=color)


x_vals = np.linspace(-3, 5, 100)  
y_vals = -(weights[0] * x_vals + bias) / weights[1] 
plt.plot(x_vals, y_vals, 'k--')  


plt.show()