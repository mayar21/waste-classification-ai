import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize

# Ensure result directory exists
os.makedirs("result/figures", exist_ok=True)
os.makedirs("result/reports", exist_ok=True)

# 1. SETUP & DATA LOADING
val_dir = "dataset/val"
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

val_data = datasets.ImageFolder(val_dir, transform=val_transform)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
classes = val_data.classes

# 2. LOAD TRAINED MODEL WEIGHTS
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Evaluating using device: {device}")

model = models.mobilenet_v2(pretrained=False) 
model.classifier[1] = nn.Linear(model.last_channel, 6)

model.load_state_dict(torch.load("waste_classifier.pth", map_location=device))
model.to(device)
model.eval()

# 3. COLLECT PREDICTIONS & PROBABILITIES
all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

print("Data collection complete. Saving evaluation plots & reports...")

# 4. PLOT & SAVE 1: CONFUSION MATRIX
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
plt.title('Confusion Matrix - Waste Classification')
plt.ylabel('Actual Classes')
plt.xlabel('Predicted Classes')
plt.tight_layout()
plt.savefig("result/figures/confusion_matrix.png")
plt.close()

# 5. PLOT & SAVE 2: CLASSIFICATION REPORT HEATMAP
report_dict = classification_report(all_labels, all_preds, target_names=classes, output_dict=True)
df_report = pd.DataFrame(report_dict).iloc[:-1, :6].T
df_report.to_csv("result/reports/classification_report.csv")

plt.figure(figsize=(10, 5))
sns.heatmap(df_report, annot=True, cmap="YlGnBu", fmt=".2f", linewidths=0.5)
plt.title("Classification Metrics Per Class")
plt.xlabel("Metrics")
plt.ylabel("Waste Classes")
plt.tight_layout()
plt.savefig("result/figures/classification_metrics.png")
plt.close()

# 6. PLOT & SAVE 3: ROC CURVES
y_test_bin = label_binarize(all_labels, classes=range(6))
plt.figure(figsize=(9, 7))
for i in range(6):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], all_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'ROC {classes[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curves')
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig("result/figures/roc_curves.png")
plt.close()

print("All evaluation plots and reports saved successfully in 'result/' directory!")
