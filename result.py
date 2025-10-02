import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v3_large
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report
)
import time
import os
import pandas as pd

# Define device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Test dataset directory
TEST_DATASET_DIR = 'test_dataset/'

# Assume 5 classes
NUM_CLASSES = 5
CLASS_NAMES = ['hello', 'help', 'peace', 'sorry', 'thank_you']

# Check dataset integrity
def check_dataset(dataset_dir):
    try:
        dataset = datasets.ImageFolder(dataset_dir)
        class_counts = {cls: 0 for cls in dataset.classes}
        for _, label in dataset.samples:
            class_counts[dataset.classes[label]] += 1
        return dataset.classes, class_counts
    except Exception as e:
        print(f"Error loading dataset {dataset_dir}: {e}")
        return [], {}

# Load and validate test dataset
test_classes, test_class_counts = check_dataset(TEST_DATASET_DIR)
print(f"Test dataset classes: {test_classes}")
print(f"Test dataset distribution: {test_class_counts}")
if len(test_classes) != NUM_CLASSES:
    print(f"Error: Expected {NUM_CLASSES} classes, found {len(test_classes)}. Exiting.")
    exit()
if test_classes != CLASS_NAMES:
    print(f"Warning: Test dataset classes {test_classes} do not match expected {CLASS_NAMES}. Using dataset classes.")
    CLASS_NAMES = test_classes
if not all(count == 20 for count in test_class_counts.values()):
    print(f"Error: Expected 20 images per class, found: {test_class_counts}. Exiting.")
    exit()

# Transform (MobileNetV3 standard)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load test dataset
try:
    test_dataset = datasets.ImageFolder(TEST_DATASET_DIR, transform=transform)
    if len(test_dataset) != 100:
        print(f"Error: Expected 100 images in test_dataset, found {len(test_dataset)}. Exiting.")
        exit()
except Exception as e:
    print(f"Error loading test dataset: {e}. Exiting.")
    exit()
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Function to get model size
def get_model_size(model_path):
    if os.path.exists(model_path):
        return os.path.getsize(model_path) / (1024 * 1024)  # MB
    return 0

# Function to count parameters
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Function to check model predictions
def check_model_predictions(model, loader, device, class_names):
    model.eval()
    unique_preds = set()
    sample_predictions = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            probs = F.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            unique_preds.update(preds.cpu().numpy())
            for i in range(min(5, len(imgs))):
                sample_predictions.append({
                    'label': class_names[labels[i].item()],
                    'predicted': class_names[preds[i].item()],
                    'probabilities': {class_names[j]: probs[i][j].item() for j in range(len(class_names))}
                })
            break
    return unique_preds, sample_predictions

# Evaluation function
def evaluate_model(model, loader, device, num_classes, class_names):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    inference_times = []
    
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            start_time = time.time()
            outputs = model(imgs)
            inference_times.append(time.time() - start_time)
            preds = torch.argmax(outputs, dim=1)
            probs = F.softmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Debug prediction diversity
    unique_preds = np.unique(all_preds)
    print(f"Unique predicted classes: {[class_names[i] for i in unique_preds]} ({len(unique_preds)} classes)")
    
    # Metrics
    acc = accuracy_score(all_labels, all_preds)
    try:
        precision = precision_score(all_labels, all_preds, average=None, zero_division=0)
        recall = recall_score(all_labels, all_preds, average=None, zero_division=0)
        f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)
        macro_precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
        macro_recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
        macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        weighted_precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        weighted_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        weighted_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    except ValueError as e:
        print(f"Error computing precision/recall/F1: {e}. Setting to 0.")
        precision = np.zeros(num_classes)
        recall = np.zeros(num_classes)
        f1 = np.zeros(num_classes)
        macro_precision = macro_recall = macro_f1 = 0.0
        weighted_precision = weighted_recall = weighted_f1 = 0.0
    
    # ROC-AUC
    roc_auc = 0.0
    try:
        if num_classes > 2:
            roc_auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
        else:
            roc_auc = roc_auc_score(all_labels, all_probs[:, 1])
    except ValueError as e:
        print(f"Error computing ROC-AUC: {e}. Setting to 0.")
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds, labels=range(num_classes))
    
    # Per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    per_class_acc = np.nan_to_num(per_class_acc, nan=0.0)
    
    # Average inference time
    avg_inf_time = np.mean(inference_times)
    
    return {
        'overall_accuracy': acc,
        'per_class_accuracy': dict(zip(class_names, per_class_acc)),
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'weighted_precision': weighted_precision,
        'weighted_recall': weighted_recall,
        'weighted_f1': weighted_f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm.tolist(),
        'per_class_precision': dict(zip(class_names, precision)),
        'per_class_recall': dict(zip(class_names, recall)),
        'per_class_f1': dict(zip(class_names, f1)),
        'avg_inference_time': avg_inf_time
    }

# Teacher model configuration
model_info = {
    'name': 'teacher',
    'path': 'teacher_g.pth',
    'model': mobilenet_v3_large(weights=None),
    'loader': test_loader,
    'input_size': 224
}

# Modify classifier for 5 classes
model_info['model'].classifier = nn.Sequential(
    nn.Linear(960, 1280), nn.Hardswish(), nn.Dropout(p=0.2), nn.Linear(1280, NUM_CLASSES)
)

# Evaluate
print(f"\n=== Evaluating {model_info['name'].upper()} ===")
if not os.path.exists(model_info['path']):
    print(f"Model {model_info['name']} not found at {model_info['path']}. Exiting.")
    exit()

model = model_info['model']
try:
    model.load_state_dict(torch.load(model_info['path'], map_location=device))
except Exception as e:
    print(f"Error loading {model_info['name']} from {model_info['path']}: {e}. Exiting.")
    exit()

model.to(device)

# Check predictions
unique_preds, sample_predictions = check_model_predictions(model, test_loader, device, CLASS_NAMES)
print(f"Sample predictions (first 5):")
for sp in sample_predictions:
    print(f"True: {sp['label']}, Predicted: {sp['predicted']}, Probabilities: {sp['probabilities']}")
if len(unique_preds) < NUM_CLASSES:
    print(f"Warning: Model predicts only {len(unique_preds)} classes: {[CLASS_NAMES[i] for i in unique_preds]}.")

# Evaluate
metrics = evaluate_model(model, model_info['loader'], device, NUM_CLASSES, CLASS_NAMES)

# Add model-specific info
metrics['num_parameters'] = count_parameters(model)
metrics['file_size_mb'] = get_model_size(model_info['path'])

# Print summary
print(f"\n=== {model_info['name'].upper()} Model Metrics ===")
print(f"Number of Parameters: {metrics['num_parameters']:,}")
print(f"File Size: {metrics['file_size_mb']:.2f} MB")
print(f"Overall Accuracy: {metrics['overall_accuracy']:.4f}")
print(f"Macro F1: {metrics['macro_f1']:.4f}")
print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
print(f"Avg Inference Time per Batch: {metrics['avg_inference_time']:.6f} seconds")
print("Per-Class Accuracy:", {k: f"{v:.4f}" for k, v in metrics['per_class_accuracy'].items()})
print("Per-Class Precision:", {k: f"{v:.4f}" for k, v in metrics['per_class_precision'].items()})
print("Per-Class Recall:", {k: f"{v:.4f}" for k, v in metrics['per_class_recall'].items()})
print("Per-Class F1:", {k: f"{v:.4f}" for k, v in metrics['per_class_f1'].items()})
print("Confusion Matrix:\n", np.array(metrics['confusion_matrix']))

# Save to CSV
csv_data = [{
    'Model': model_info['name'],
    'Num_Parameters': metrics['num_parameters'],
    'File_Size_MB': metrics['file_size_mb'],
    'Overall_Accuracy': metrics['overall_accuracy'],
    'Macro_Precision': metrics['macro_precision'],
    'Macro_Recall': metrics['macro_recall'],
    'Macro_F1': metrics['macro_f1'],
    'Weighted_Precision': metrics['weighted_precision'],
    'Weighted_Recall': metrics['weighted_recall'],
    'Weighted_F1': metrics['weighted_f1'],
    'ROC_AUC': metrics['roc_auc'],
    'Avg_Inference_Time_s': metrics['avg_inference_time'],
    'Confusion_Matrix': str(metrics['confusion_matrix']),
    **{f'Accuracy_{cls}': metrics['per_class_accuracy'].get(cls, 0) for cls in CLASS_NAMES},
    **{f'Precision_{cls}': metrics['per_class_precision'].get(cls, 0) for cls in CLASS_NAMES},
    **{f'Recall_{cls}': metrics['per_class_recall'].get(cls, 0) for cls in CLASS_NAMES},
    **{f'F1_{cls}': metrics['per_class_f1'].get(cls, 0) for cls in CLASS_NAMES}
}]
df = pd.DataFrame(csv_data)
csv_path = f"{model_info['name']}_test_results.csv"
df.to_csv(csv_path, index=False)
print(f"\nResults saved to '{csv_path}'")