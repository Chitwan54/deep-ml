import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))
    
def activation_derivatives(x: float) -> dict[str, float]:
    """
    Compute the derivatives of Sigmoid, Tanh, and ReLU at a given point x.
    
    Args:
        x: Input value
        
    Returns:
        Dictionary with keys 'sigmoid', 'tanh', 'relu' and their derivative values
    """
    # Your code here
    d_sigmoid = sigmoid(x) * (1 - sigmoid(x))

    d_tanh = 1 - (math.tanh(x)) ** 2

    d_relu = 1 if x > 0 else 0

    return {
        'sigmoid' : d_sigmoid,
        'tanh' : d_tanh,
        'relu' : d_relu
    }
