from fastapi import FastAPI
app = FastAPI()
from fastapi import FastAPI
import torch
import torch.nn as nn

# ✅ create app (THIS FIXES YOUR ERROR)
app = FastAPI()

# Model
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)

# Load model
model = SimpleModel()
model.load_state_dict(torch.load("model.pth"))
model.eval()

# Home API
@app.get("/")
def home():
    return {"message": "API is running"}

# Prediction API
@app.get("/predict")
def predict(x: float):
    input_tensor = torch.tensor([[x]])
    output = model(input_tensor).item()
    return {"prediction": output}