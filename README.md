# Fashion-MNIST-Classifier

A beginner friendly deep learning project where an Artificial Neural Network looks at a clothing image and predicts which of 10 categories it belongs to.

This project includes two parts:

- Jupyter Notebook for analysis, training and tuning the model.

- GUI app using Tkinter to test the model on your own photos.

## 📂 Project Files:

```
Fashion-MNIST-Classifier/
│
├── ANN_Model.ipynb        # Model building, tuning and evaluation
├── UI.py                  # GUI version using Tkinter
├── models/
│   └── ANN Model.keras    # Trained model
├── fashion-mnist.csv      # Dataset (add it yourself, about 155 MB)
└── README.md              # Project documentation
```

## 👕 Dataset:

- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) with 70,000 grayscale images of 28×28 pixels.
- 10 classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag and Ankle boot.
- Split: 81% training, 9% validation, 10% testing.

## 🧠 Model:

- Baseline ANN Model, then hyperparameter tuning with **Keras Tuner**.
- Final layers: 192 (Sigmoid) → 128 (Sigmoid) → 160 (Tanh) → 10 (Softmax).
- Batch Normalization and Dropout after each hidden layer.
- Adam optimizer with Early Stopping.

## 📊 Results:

| Model    | Training Accuracy | Test Accuracy |
| -------- | ----------------- | ------------- |
| Baseline | 89.61%            | 88.07%        |
| Tuned    | 89.96%            | **88.26%**    |

## 🖥️ GUI Version:

✨ Features:

- Upload a clothing photo.
- Preview of the 28×28 image the model sees.
- Predicted class with confidence score.
- Clear button to try another photo.

▶️ How to Run

```bash
python UI.py
```

[Make sure ANN Model.keras is inside the models folder. Use a photo with one item on a plain background.]

## 📓 Notebook Version:

▶️ How to Run

Open `ANN_Model.ipynb` and run all cells. Keep `fashion-mnist.csv` in the same folder.

## 🛠️ Requirements:

- Python 3.12
- Tkinter
- Install the libraries:

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow keras-tuner pillow scipy
```

## 📚 Concepts Used:

- Artificial Neural Networks.
- Train, validation and test split.
- Feature scaling.
- Batch Normalization, Dropout and Early Stopping.
- Hyperparameter tuning.
- Image preprocessing.

## 👨‍💻 Author:

Yash,
A learning project to understand neural networks.

⭐ If you like this project, don’t forget to star the repository on GitHub!

# 📸 Preview:

<img width="812" height="569" alt="Screenshot 2026-12-27 154410" src="https://github.com/user-attachments/assets/d8607fa2-782d-44b0-8328-73493cbfdb03" />
