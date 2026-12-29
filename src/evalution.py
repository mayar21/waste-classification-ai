import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize

# =====================================================================
# 1. SETUP & DATA LOADING
# =====================================================================
val_dir = "dataset/val"

# Using the exact same transforms as training (without augmentation)
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

val_data = datasets.ImageFolder(val_dir, transform=val_transform)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
classes = val_data.classes

# =====================================================================
# 2. LOAD TRAINED MODEL WEIGHTS
# =====================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Evaluating using device: {device}")

# Reconstruct architecture
model = models.mobilenet_v2(pretrained=False) 
model.classifier[1] = nn.Linear(model.last_channel, 6)

# Load the saved .pth file
model.load_state_dict(torch.load("waste_classifier.pth", map_location=device))
model.to(device)
model.eval()

# =====================================================================
# 3. COLLECT PREDICTIONS & PROBABILITIES
# =====================================================================
all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        outputs = model(images)
        
        # Get probabilities for ROC Curve
        probs = torch.softmax(outputs, dim=1)
        
        # Get hard predictions for Confusion Matrix
        _, preds = torch.max(outputs, 1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

print("Data collection complete. Generating plots...\n")

# =====================================================================
# 4. PLOT 1: CONFUSION MATRIX
# =====================================================================
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
plt.title('Confusion Matrix - Waste Classification')
plt.ylabel('Actual Classes')
plt.xlabel('Predicted Classes')
plt.tight_layout()
plt.show()

# =====================================================================
# 5. PLOT 2: PRECISION, RECALL, F1-SCORE HEATMAP
# =====================================================================
report_dict = classification_report(all_labels, all_preds, target_names=classes, output_dict=True)
df_report = pd.DataFrame(report_dict).iloc[:-1, :6].T  # Isolate main classes

plt.figure(figsize=(10, 5))
sns.heatmap(df_report, annot=True, cmap="YlGnBu", fmt=".2f", linewidths=0.5)
plt.title("Classification Metrics Per Class")
plt.xlabel("Metrics")
plt.ylabel("Waste Classes")
plt.tight_layout()
plt.show()

# =====================================================================
# 6. PLOT 3: ERROR ANALYSIS GRID (MISCLASSIFIED IMAGES)
# =====================================================================
misclassified_indices = [i for i, (p, l) in enumerate(zip(all_preds, all_labels)) if p != l]

if len(misclassified_indices) > 0:
    plt.figure(figsize=(12, 8))
    columns = 3
    rows = 2
    display_count = min(6, len(misclassified_indices)) # Show up to 6 errors
    
    for i in range(display_count):
        idx = misclassified_indices[i]
        img, actual_label = val_data[idx]
        
        # Convert torch tensor back to HWC format for matplotlib
        img = img.permute(1, 2, 0).numpy() 
        predicted_label = all_preds[idx]
        
        plt.subplot(rows, columns, i + 1)
        plt.imshow(img)
        plt.title(f"Pred: {classes[predicted_label]}\nActual: {classes[actual_label]}", color='red')
        plt.axis('off')
        
    plt.suptitle("Sample of Model Misclassifications", fontsize=16, weight='bold')
    plt.tight_layout()
    plt.show()
else:
    print("Incredible! No misclassified images found.")

# =====================================================================
# 7. PLOT 4: MULTI-CLASS ROC CURVE & AUC
# =====================================================================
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
plt.show()