# --- cell 1 ---
import numpy as np

class NeuralNetwork:
    '''
    Build a neural network from scratch using only NumPy.
    Required architecture: 784 → 128 (ReLU) → 10 (Softmax)
    '''
    def __init__(self, input_size=784, hidden_size=128, output_size=10, lr=0.01):
        '''
        Initialize network parameters.
        Use small random initialization (e.g., Xavier/He initialization).
        '''
        self.lr = lr
        # TODO: Initialize weights and biases
        # Hint: Use np.random.randn() with proper scaling
        mu1, mu2 = (0, 0)
        sigma1 = np.sqrt(2 / (input_size + hidden_size))
        sigma2 = np.sqrt(2 / (hidden_size + output_size))
        
        self.W1 = np.random.randn(input_size, hidden_size) * sigma1
        self.W2 = np.random.randn(hidden_size, output_size) * sigma2
        
        self.b1 = np.zeros(hidden_size)
        self.b2 = np.zeros(output_size)
        
        self.a1 = None
        self.a2 = None
        
    def relu(self, x):
        return np.maximum(0, x)
        
    def softmax(self, x):
        shifted = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(shifted)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def forward(self, X):
        '''
        Forward pass through the network.
        
        Args:
            X: Input batch, shape (N, 784)
        
        Returns:
            probs: Class probabilities, shape (N, 10)
        
        Must cache intermediate values for backward pass!
        '''
        # TODO: Implement forward pass
        # Layer 1: X @ W1 + b1, then ReLU
        y1 = X @ self.W1 + self.b1
        self.a1 = self.relu(y1)
        
        # Layer 2: hidden @ W2 + b2, then Softmax
        y2 = y1 @ self.W2 + self.b2
        self.a2 = self.softmax(y2)
        
        return self.a2
    
    def backward(self, X, y, probs):
        N = X.shape[0]

        Y = np.zeros_like(probs)
        Y[np.arange(N), y] = 1.0

        loss = -np.mean(np.sum(Y * np.log(probs + 1e-12), axis=1))

        # softmax + cross-entropy gradient at the output scores
        dz2 = (probs - Y) / N

        # layer 2: z2 = a1 @ W2 + b2
        dW2 = self.a1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        da1 = dz2 @ self.W2.T

        # ReLU: pass the gradient only where the hidden pre-activation was positive
        dz1 = da1 * (self.a1 > 0)

        # layer 1: z1 = X @ W1 + b1
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0)

        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

        return loss
    
    def train_step(self, X, y):
        '''
        Complete training step: forward + backward + update.
        
        Args:
            X: Input batch, shape (N, 784)
            y: True labels, shape (N,)
        
        Returns:
            loss: Scalar loss value
        '''
        probs = self.forward(X)
        loss = self.backward(X, y, probs)
        return loss
    
    def predict(self, X):
        '''
        Predict class labels.
        
        Args:
            X: Input batch, shape (N, 784)
        
        Returns:
            predictions: Predicted class labels, shape (N,)
        '''
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

# --- cell 2 ---
