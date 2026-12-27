import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    # Calculate raw input score per sample, then add bias
    forward_pass = [sum(features[i][j] * weights[j] for j in range(len(weights))) + bias for i in range(len(features))]

    # Apply activation function to get predicted probabilities
    probabilities = [sigmoid(score) for score in forward_pass]

    # Compute Mean Squared Error: mean of (pred - label)^2
    mse = sum([(probabilities[i] - labels[i]) ** 2 for i in range(len(probabilities))]) / len(probabilities)

    return probabilities, mse