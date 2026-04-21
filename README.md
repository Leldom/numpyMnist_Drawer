# MNIST Digit Recognizer — from scratch with NumPy

A handwritten digit classifier built entirely with NumPy — no PyTorch, no TensorFlow. Includes a web interface where you can draw digits and get live predictions.

## How it works

The neural network is a 2-layer fully connected network trained with backpropagation and Adam optimizer on the [MNIST dataset](https://www.kaggle.com/competitions/digit-recognizer/data).

```
Input (784)  →  Hidden Layer ReLU (128)  →  Output Softmax (10)
```

- **Training accuracy:** ~100% (after 400 iterations)
- **Dev accuracy:** see notebook output after training
- **Optimizer:** Adam (β₁=0.9, β₂=0.999)
- **Weight init:** He initialization

## Project structure

```
├── mnist.ipynb      # Training notebook
├── server.py        # FastAPI backend
├── static/
│   └── index.html   # Drawing interface
├── model.npz        # Saved weights
└── train.csv        # MNIST training data (Kaggle)
```

## Setup

```bash
pip install numpy pandas fastapi uvicorn pydantic
```

You also need `train.csv` — the MNIST dataset in CSV format (1 label column + 784 pixel columns). It can be downloaded without an account from various mirrors, e.g. via the [Kaggle digit-recognizer dataset](https://www.kaggle.com/competitions/digit-recognizer/data) or other public MNIST CSV mirrors.

## Usage

**1. Train the model**

Open `mnist.ipynb` and run all cells. This trains the network and saves the weights to `model.npz`.

**2. Start the server**

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

**3. Open the app**

Go to [http://localhost:8000](http://localhost:8000), draw a digit, and click **Erkennen**.

The app automatically centers and scales your drawing to 28×28 pixels (matching the MNIST preprocessing) before sending it to the model. A small preview shows exactly what the model receives.

## API

`POST /api/predict`

```json
{ "pixels": [0.0, 0.21, ...] }
```

Returns:

```json
{ "digit": 7, "probabilities": [0.01, 0.02, ...] }
```
