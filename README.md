# Fashion-MNIST-Classifier

A beginner friendly deep learning project where Artificial Neural Network (ANN) and Convolutional Neural Network (CNN) models look at a clothing image and predict which of 10 categories it belongs to.

This project includes two parts:

- Jupyter Notebooks for analysis, training and tuning both ANN and CNN models.

- GUI app using Tkinter to test either model on your own photos.

## 📂 Project Files:

```
Fashion-MNIST-Classifier/
│
├── notebooks/
│   ├── ANN_Model.ipynb    # ANN building, tuning and evaluation
│   └── CNN_Model.ipynb    # CNN building, tuning and evaluation
├── models/
│   ├── ANN Model.keras    # Trained ANN model
│   └── CNN Model.keras    # Trained CNN model
├── data/
│   └── fashion-mnist.csv  # Dataset (about 155 MB, tracked via Git LFS)
├── UI.py                  # GUI version using Tkinter (supports CNN & ANN)
└── README.md              # Project documentation
```

## 👕 Dataset:

- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) with 70,000 grayscale images of 28×28 pixels.
- 10 classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag and Ankle boot.
- Split: 81% training, 9% validation, 10% testing.

## 🧠 Models:

### ANN (`notebooks/ANN_Model.ipynb`)

- Baseline ANN Model, then hyperparameter tuning with **Keras Tuner**.
- Final layers: 192 (Sigmoid) → 128 (Sigmoid) → 160 (Tanh) → 10 (Softmax).
- Batch Normalization and Dropout after each hidden layer.
- Adam optimizer with Early Stopping.

### CNN (`notebooks/CNN_Model.ipynb`)

- Baseline CNN Model, then hyperparameter tuning with **Keras Tuner**.
- Final layers: Conv2D(128, ReLU) → BatchNorm → MaxPool2D → Conv2D(256, ReLU) → BatchNorm → MaxPool2D → Flatten → 3 × [Dense(256, ReLU) → BatchNorm → Dropout] → Dense(10, Softmax).
- Early Stopping on validation loss.

## 📊 Results:

| Model        | Training Accuracy | Test Accuracy |
| ------------ | ----------------- | ------------- |
| ANN Baseline | 89.61%            | 88.07%        |
| ANN Tuned    | 89.96%            | 88.26%        |
| CNN Baseline | 96.10%            | 91.99%        |
| CNN Tuned    | 96.27%            | **92.00%**    |

## 🖥️ GUI Version:

✨ Features:

- Switch between **CNN** and **ANN** models directly in the UI (defaults to CNN).
- Upload a clothing photo (with automatic background removal).
- Preview of the 28×28 image the model sees.
- Live animated probability bars with predicted class and confidence score.
- Clear button to try another photo.

▶️ How to Run

```bash
python UI.py
```

[Make sure `CNN Model.keras` and/or `ANN Model.keras` are inside the `models` folder. Use a photo with one item on a plain background.]

## 📓 Notebook Version:

▶️ How to Run

Open `notebooks/ANN_Model.ipynb` or `notebooks/CNN_Model.ipynb` and run all cells. Keep `fashion-mnist.csv` accessible to the notebook.

## 🛠️ Requirements:

- Python 3.12
- Tkinter
- Install the libraries:

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow keras-tuner pillow scipy
```

## 📚 Concepts Used:

- Artificial Neural Networks (ANN) & Convolutional Neural Networks (CNN).
- Conv2D, MaxPooling2D, and Flatten layers.
- Train, validation and test split.
- Feature scaling.
- Batch Normalization, Dropout and Early Stopping.
- Hyperparameter tuning (Keras Tuner).
- Image preprocessing.

## 👨‍💻 Author:

Yash,
A learning project to understand neural networks.

⭐ If you like this project, don’t forget to star the repository on GitHub!

## 📸 Preview (CNN vs ANN)

<table>
  <tr>
    <th align="center">CNN (92.00% Test Accuracy)</th>
    <th align="center">ANN (88.26% Test Accuracy)</th>
  </tr>
  <tr>
    <td align="center">
      <img src="https://github.com/user-attachments/assets/d31ce681-6fdc-4a07-8297-1cee768b55ee" alt="CNN Preview" width="100%" />
    </td>
    <td align="center">
      <img src="https://github.com/user-attachments/assets/60675cc9-3b0b-4fee-b5bd-575d0b2482fb" alt="ANN Preview" width="100%" />
    </td>
  </tr>
</table>
