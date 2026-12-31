# MNIST Neural Network from Scratch:

- A simple Artificial Neural Network (ANN) built from scratch using **NumPy** to learn how neural networks work under the hood; covering forward propagation, backpropagation, and mini-batch gradient descent.

- An interactive Tkinter drawing app for live digit recognition.

---

## Project Files:

```
Neural Network/
│
├── model.py
├── ui.py
├── model_parameters.npz
├── mnist.csv
└── README.md
```

---

## How It Works:

- **Architecture (`784 → 128 → 10`)**:
  - **Input**: 784 features (28×28 grayscale pixels normalized to `[0, 1]`).
  - **Hidden Layer**: 128 neurons with **ReLU** activation and He weight initialization.
  - **Output Layer**: 10 classes (digits `0–9`) with **Softmax** activation.
- **Training**: Mini-batch gradient descent (`batch_size=32`, `learning_rate=0.1`, `epochs=25`) with cross-entropy loss and manual backpropagation.

---

## Setup & Usage:

1. **Install dependencies:**

   ```bash
   pip install numpy pandas scikit-learn pillow
   ```

2. **Run the UI:**

   ```bash
   python ui.py
   ```

3. **Retrain the model (optional):**
   ```bash
   python model.py
   ```
   This trains on `mnist.csv` (80/20 split).
