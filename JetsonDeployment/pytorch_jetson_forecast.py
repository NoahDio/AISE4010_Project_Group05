import numpy as np
import os
import time

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def lstm_numpy_forward(X, w_ih, w_hh, b_ih, b_hh, w_out, b_out):
    """
    Runs inference for a PyTorch-trained LSTM layer followed by a Linear layer using only NumPy.
    PyTorch LSTM gate order: Input (i), Forget (f), Cell/g (g), Output (o)
    """
    batch_size, seq_len, input_size = X.shape
    hidden_size = w_hh.shape[1]
    
    # Initialize hidden state (h) and cell state (c) with zeros
    h = np.zeros((batch_size, hidden_size), dtype=np.float32)
    c = np.zeros((batch_size, hidden_size), dtype=np.float32)
    
    for t in range(seq_len):
        x_t = X[:, t, :]  # shape: [batch_size, input_size]
        
        # Gate calculations
        gates = (x_t @ w_ih.T + b_ih) + (h @ w_hh.T + b_hh)
        
        # Split into i, f, g, o gates (PyTorch layout)
        i = sigmoid(gates[:, :hidden_size])
        f = sigmoid(gates[:, hidden_size:2*hidden_size])
        g = np.tanh(gates[:, 2*hidden_size:3*hidden_size])
        o = sigmoid(gates[:, 3*hidden_size:])
        
        # Update states
        c = f * c + i * g
        h = o * np.tanh(c)
        
    # Output Linear Layer on the last sequence step's hidden state
    out = h @ w_out.T + b_out
    return out.ravel()

def main():
    # Load the converted model weights
    weights = np.load('lab6_models_pytorch.npz')
    w_ih = weights['recurrent.weight_ih_l0']
    w_hh = weights['recurrent.weight_hh_l0']
    b_ih = weights['recurrent.bias_ih_l0']
    b_hh = weights['recurrent.bias_hh_l0']
    w_out = weights['output.weight']
    b_out = weights['output.bias']

    # Load the test dataset
    test_data = np.load('test_dataset.npz')
    X_test = test_data['X_test']
    y_test = test_data['y_test']
    
    # Reshape input if 2D to [samples, sequence_length, features]
    if len(X_test.shape) == 2:
        X_test = np.expand_dims(X_test, axis=-1)

    print(f"Running NumPy-only PyTorch LSTM inference on {X_test.shape[0]} test samples...")
    
    # Measure speed on a single forecast run
    start_time = time.perf_counter()
    preds = lstm_numpy_forward(X_test, w_ih, w_hh, b_ih, b_hh, w_out, b_out)
    elapsed = time.perf_counter() - start_time
    
    print(f"Inference finished in {elapsed*1000:.2f} ms ({elapsed/len(X_test)*1000:.4f} ms per sample)")
    
    # Metrics
    mae = np.mean(np.abs(preds - y_test))
    print(f"Standardized MAE: {mae:.4f}")

if __name__ == '__main__':
    main()
