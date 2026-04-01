import torch
from model import IrisModel
from utils import load_data
from sklearn.metrics import confusion_matrix, classification_report
from plots import plot_confusion_matrix

X_train, X_test, y_train, y_test, _ = load_data()

model = IrisModel()
model.load_state_dict(torch.load("iris_model.pth"))
model.eval()

with torch.no_grad():
    outputs = model(X_test)
    _, predicted = torch.max(outputs, 1)

accuracy = (predicted == y_test).sum().item() / y_test.size(0)

print(f"Accuracy: {accuracy*100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predicted))

print("\nClassification Report:")
print(classification_report(y_test, predicted))
plot_confusion_matrix(y_test, predicted)