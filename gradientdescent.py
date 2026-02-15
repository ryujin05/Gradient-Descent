import numpy as np

# Tao du lieu
X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X + np.random.rand(100, 1)

def gd(X, y, a=0.1, epochs=100):
    n = len(y)
    w = 0.0
    b = 0.0
    cost_history = []
    for _ in range(epochs):
        y_pred = w * X + b
        loss = np.mean((y_pred - y) ** 2)
        cost_history.append(loss)
        dw = (2 / n) * np.sum(X * (y_pred - y))
        db = (2 / n) * np.sum(y_pred - y)
        w = w - a * dw
        b = b - a * db
    return w, b, cost_history

w_final, b_final, costs = gd(X, y)
print(f"y={w_final:2f}x+{b_final:2f}")