import os, json, time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

DATA_DIR = "data"
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 5
LR = 0.001
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE)

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), train_tf)
val_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "val"), val_tf)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

print("train:", len(train_ds), "val:", len(val_ds), "classes:", train_ds.classes)

model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)

for p in model.features.parameters():
    p.requires_grad = False

model.classifier = nn.Sequential(
    nn.Linear(512 * 7 * 7, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, 2),
)

model = model.to(DEVICE)

trainable = [p for p in model.parameters() if p.requires_grad]
print("trainable params:", sum(p.numel() for p in trainable))

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(trainable, lr=LR)

history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_acc = 0.0

for epoch in range(EPOCHS):
    start = time.time()

    model.train()
    run_loss, run_correct, run_total = 0.0, 0, 0
    for images, labels in train_dl:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        run_loss += loss.item() * images.size(0)
        run_correct += (outputs.argmax(1) == labels).sum().item()
        run_total += images.size(0)

    train_loss = run_loss / run_total
    train_acc = run_correct / run_total

    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in val_dl:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            val_correct += (outputs.argmax(1) == labels).sum().item()
            val_total += images.size(0)

    val_loss = val_loss / val_total
    val_acc = val_correct / val_total

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "vgg_model.pth")

    print("epoch", epoch + 1, "/", EPOCHS,
          "train_loss", round(train_loss, 4), "train_acc", round(train_acc, 4),
          "val_loss", round(val_loss, 4), "val_acc", round(val_acc, 4),
          "time", round(time.time() - start, 1), "s")

with open("vgg_history.json", "w") as f:
    json.dump(history, f)

print("best val acc:", round(best_acc, 4))
