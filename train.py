import torch
import torch.nn as nn
import torch.optim as optim
from model import IrisModel
from utils import load_data

X_train, X_test, y_train, y_test, scaler = load_data()

model = IrisModel()

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

epochs = 100

for epoch in range(epochs):
    model.train()

    outputs = model(X_train)
    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

torch.save(model.state_dict(), "iris_model.pth")

print("Model zapisany jako iris_model.pth")