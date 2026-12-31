# ============================== Importing Libraries ==============================

import numpy as np

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score


# ============================== ANN Model ==============================

class Neural_Network:

    # Intializing Hyper-Parameters:
    def __init__(self, hidden_layers, learning_rate=0.001, epochs=10, batch_size=32):

        self.hidden_layers = list(hidden_layers)
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.loss = []


    # Activation Function:
    @staticmethod
    def relu(z):

        return np.maximum(0, z)

    @staticmethod
    def relu_derivative(z):

        return np.where(z > 0, 1, 0)

    @staticmethod
    def softmax(z):

        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)


    # Forward Propogation:
    @staticmethod
    def forward_propogation(W, B, X):

        A = [X]
        Z = []

        for l in range(len(W)):

            z = np.dot(A[l], W[l]) + B[l]

            if (l == len(W)-1):
                a = Neural_Network.softmax(z)

            else:
                a = Neural_Network.relu(z)

            Z.append(z)
            A.append(a)

        return A, Z

    # Back Propogation:
    @staticmethod
    def back_propogation(A, Z, W, Y):

        m = Y.shape[0]

        dW = [None] * len(W)
        dB = [None] * len(W)

        dZ = (A[-1] - Y) / m                

        for l in reversed(range(len(W))):

            dW[l] = np.dot(A[l].T, dZ)            
            dB[l] = np.sum(dZ, axis=0)

            if (l > 0):
                dA_prev = np.dot(dZ, W[l].T)                
                dZ = dA_prev * Neural_Network.relu_derivative(Z[l-1])                

        return dW, dB


    # Model Training:
    def fit(self, X_train, y_train):

        # Neural Network Architecture:
        nn_architecture = [X_train.shape[1], *self.hidden_layers, y_train.shape[1]]

        # Intializing W and Bes:
        W = []
        B = []

        for i in range(1, len(nn_architecture)):

            w = np.random.randn(nn_architecture[i-1], nn_architecture[i]) *  np.sqrt(2 / nn_architecture[i-1])
            W.append(w)

            b = np.zeros(nn_architecture[i])
            B.append(b)

        # Mini-Batch Gradient Descent:
        for epoch in range(self.epochs):

            indices = np.random.permutation(X_train.shape[0])
            X_shuffled = X_train[indices] 
            y_shuffled = y_train[indices]

            batch_loss = []

            for j in range(0, X_train.shape[0], self.batch_size):

                X_Batch = X_shuffled[j : j + self.batch_size]
                Y_Batch = y_shuffled[j : j + self.batch_size]

                # Forward Propogation:
                A, Z = Neural_Network.forward_propogation(W, B, X_Batch)

                # Calculating Loss:
                loss_per_batch = -np.mean(np.sum(Y_Batch * np.log(A[-1] + 1e-9), axis=1))
                batch_loss.append(loss_per_batch)

                # Back Propogation:
                dW, dB = Neural_Network.back_propogation(A, Z, W, Y_Batch) 

                # Updating Weights and Bias:
                for l in range(len(W)):

                    W[l] = W[l] - (self.learning_rate * dW[l])
                    B[l] = B[l] - (self.learning_rate * dB[l])

            # Average Loss:
            loss = np.mean(batch_loss)
            self.loss.append(loss)
            print(f"Iteration: {epoch+1} ============================== Loss: {loss}")

        self.W = W
        self.B = B


    # Model Prediction:
    def predict(self, X_test):

        A, Z =  Neural_Network.forward_propogation(self.W, self.B, X_test)

        return np.argmax(A[-1], axis=1)

    
    # Predicted Probabilties of each class:
    def predict_proba(self, X_test):

        A, Z = Neural_Network.forward_propogation(self.W, self.B, X_test)

        return A[-1]


    # Saving Model Weights and Bias:
    def save(self):

        params = {}

        for l in range(len(self.W)):

            params[f'W{l}'] = self.W[l]
            params[f'B{l}'] = self.B[l]

        return np.savez('model_parameters.npz', **params)


    # Load Model Weights and Bias:
    def load(self):

        data = np.load('model_parameters.npz')

        num_layers = len(data.files) // 2

        self.W = []
        self.B = []

        for l in range(num_layers):

            self.W.append(data[f'W{l}'])
            self.B.append(data[f'B{l}'])


# ============================== Main Execution ==============================

if __name__ == "__main__":


    # === Importing Dataset ==============================

    data = pd.read_csv('mnist.csv.gz')


    # === Train-Test-Split ==============================

    X = np.array(data.drop(columns=['label']))
    y = np.array(data['label'])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=69)


    # === Feature Pre-Processing ==============================

    X_train = X_train / 255.0
    X_test = X_test / 255.0

    classes = np.unique(y)
    encode = OneHotEncoder(categories=[classes], sparse_output=False)
    y_train = encode.fit_transform(y_train.reshape(-1,1))
    y_test = encode.transform(y_test.reshape(-1,1))


    # === Model Building & Training ==============================

    model = Neural_Network(
        hidden_layers=[128],
        learning_rate=0.1,
        epochs=25,
        batch_size=32
    )

    model.fit(X_train, y_train)
    print("\nModel Trained Successfully!")


    # === Model Evaluation ==============================

    y_pred = model.predict(X_test)

    print(f"\nAccuracy Score: {accuracy_score(np.argmax(y_test, axis=1), y_pred) * 100:.2f}%")


    # === Saving Weights and Bias ==============================

    model.save()
    print('\nModel Weights and Bias Saved Successfully!')