import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST"],
    allow_headers=["*"],
)

data = np.load("model.npz")
W1, b1, W2, b2 = data["W1"], data["b1"], data["W2"], data["b2"]


def ReLU(Z):
    return np.maximum(Z, 0)


def softmax(Z):
    return np.exp(Z) / np.sum(np.exp(Z))


def forward_prop(W1, b1, W2, b2, X):
    Z1 = W1.dot(X) + b1
    A1 = ReLU(Z1)
    Z2 = W2.dot(A1) + b2
    A2 = softmax(Z2)
    return A2


class PredictRequest(BaseModel):
    pixels: list[float]


@app.post("/api/predict")
def predict(req: PredictRequest):
    X = np.array(req.pixels).reshape(784, 1)
    A2 = forward_prop(W1, b1, W2, b2, X)
    digit = int(np.argmax(A2))
    probabilities = [float(A2[i, 0]) for i in range(10)]
    return {"digit": digit, "probabilities": probabilities}


@app.get("/")
def index():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")
