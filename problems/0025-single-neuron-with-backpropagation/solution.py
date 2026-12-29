import numpy as np

def forward_pass(X, W, b):
    return X @ W + b

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def mse(y, y_hat):
    return np.mean((y - y_hat) ** 2)

def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):

    updated_weights = initial_weights
    updated_bias = initial_bias
    mse_values = []

    for epoch in range(epochs):
        # 1. forward_pass
        z = forward_pass(features, updated_weights, updated_bias)
        y_hat = sigmoid(z)

        # 2. comput mse
        mse_ = mse(labels, y_hat)
        mse_values.append(np.round(mse_, 4))

        # 3. compute gradients
        N = len(labels)
        d_loss_dz = (2 / N) * (y_hat - labels) * y_hat * (1 - y_hat)
        grad_w = features.T @ d_loss_dz
        grad_b = np.sum(d_loss_dz)

        # 4. update weights and bias
        updated_weights = updated_weights - learning_rate * grad_w
        updated_bias = updated_bias - learning_rate * grad_b

    updated_weights = np.round(updated_weights, 4).tolist()
    updated_bias = np.round(updated_bias, 4)
    
    return updated_weights, updated_bias, mse_values