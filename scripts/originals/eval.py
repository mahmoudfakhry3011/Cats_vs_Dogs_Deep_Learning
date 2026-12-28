import os, json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR = "data"
BATCH_SIZE = 32
CLASSES = ["Cat", "Dog"]

cnn_tf = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

vgg_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

def build_cnn():
    m = SimpleCNN()
    m.load_state_dict(torch.load("cnn_model.pth", map_location=DEVICE))
    return m.to(DEVICE).eval()

def build_vgg():
    m = models.vgg16(weights=None)
    m.classifier = nn.Sequential(
        nn.Linear(512 * 7 * 7, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 2),
    )
    m.load_state_dict(torch.load("vgg_model.pth", map_location=DEVICE))
    return m.to(DEVICE).eval()

def test_loader(tf):
    ds = datasets.ImageFolder(os.path.join(DATA_DIR, "test"), tf)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False), ds

def evaluate(model, loader):
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            out = model(images)
            y_pred.extend(out.argmax(1).cpu().numpy())
            y_true.extend(labels.numpy())
    return np.array(y_true), np.array(y_pred)

def plot_curves(name):
    with open(name + "_history.json") as f:
        h = json.load(f)
    epochs = range(1, len(h["train_loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(epochs, h["train_loss"], "o-", label="train")
    a1.plot(epochs, h["val_loss"], "o-", label="validation")
    a1.set_title(name + " loss"); a1.set_xlabel("epoch"); a1.legend(); a1.grid(True, alpha=.3)
    a2.plot(epochs, h["train_acc"], "o-", label="train")
    a2.plot(epochs, h["val_acc"], "o-", label="validation")
    a2.set_title(name + " accuracy"); a2.set_xlabel("epoch"); a2.legend(); a2.grid(True, alpha=.3)
    plt.tight_layout()
    plt.savefig(name + "_curves.png", dpi=130)
    plt.close()

def run(name, model, loader, prefix):
    y_true, y_pred = evaluate(model, loader)
    acc = accuracy_score(y_true, y_pred)
    print()
    print("=====", name, "on test =====")
    print("accuracy:", round(acc, 4))
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=4))
    cm = confusion_matrix(y_true, y_pred)
    print("confusion matrix:")
    print(cm)
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASSES)
    disp.plot(cmap="Blues")
    plt.title(name + " - test confusion matrix")
    plt.tight_layout()
    plt.savefig(prefix + "_confusion.png", dpi=130)
    plt.close()
    return acc

loader_cnn, ds = test_loader(cnn_tf)
print("test images:", len(ds))

cnn = build_cnn()
acc_cnn = run("CNN", cnn, loader_cnn, "cnn")
del cnn
torch.cuda.empty_cache()

loader_vgg, _ = test_loader(vgg_tf)
vgg = build_vgg()
acc_vgg = run("VGG16", vgg, loader_vgg, "vgg")

plot_curves("cnn")
plot_curves("vgg")

plt.figure(figsize=(5, 4))
plt.bar(["CNN (from scratch)", "VGG16 (transfer)"], [acc_cnn, acc_vgg], color=["#7aa2f7", "#bb9af7"])
plt.ylim(0, 1)
plt.ylabel("test accuracy")
plt.title("CNN vs VGG16")
for i, v in enumerate([acc_cnn, acc_vgg]):
    plt.text(i, v + 0.02, str(round(v, 4)), ha="center")
plt.tight_layout()
plt.savefig("comparison.png", dpi=130)
plt.close()

print()
print("FINAL:", "CNN", round(acc_cnn, 4), "| VGG16", round(acc_vgg, 4))
