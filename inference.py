
import torch
from torchvision import models, transforms
from PIL import Image
import torch.nn as nn
import sys

CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

def load_model(model_path="scene_classifier.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 6)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model, device

def predict(image_path, model, device):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],[0.229, 0.224, 0.225])
    ])
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        confidence, pred_idx = probs.max(1)
    return CLASS_NAMES[pred_idx.item()], round(confidence.item() * 100, 2)

if __name__ == "__main__":
    image_path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
    model, device = load_model()
    label, confidence = predict(image_path, model, device)
    print(f"Prediction: {label} ({confidence}%)")
