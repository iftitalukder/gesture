import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v3_small
import numpy as np

# -------------------------
# Squeeze-and-Excitation Block
# -------------------------
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y)).view(b, c, 1, 1)
        return x * y

# -------------------------
# TinyCNN v4 (~700KB)
# -------------------------
class TinyCNNv4(nn.Module):
    def __init__(self, num_classes=5):
        super(TinyCNNv4, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.dw4 = nn.Conv2d(128, 128, 3, stride=1, padding=1, groups=128)
        self.pw4 = nn.Conv2d(128, 128, 1)
        self.bn4 = nn.BatchNorm2d(128)
        self.se = SEBlock(128)
        self.dw_extra = nn.Conv2d(128, 128, 3, stride=1, padding=1, groups=128)
        self.pw_extra = nn.Conv2d(128, 128, 1)
        self.bn_extra = nn.BatchNorm2d(128)
        self.dw = nn.Conv2d(128, 128, 3, stride=1, padding=1, groups=128)
        self.pw = nn.Conv2d(128, 192, 1)
        self.bn5 = nn.BatchNorm2d(192)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(192, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.pw4(self.dw4(x))))
        x = self.se(x)
        x = F.relu(self.bn_extra(self.pw_extra(self.dw_extra(x))))
        x = F.relu(self.bn5(self.pw(self.dw(x))))
        x = self.gap(x).view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)

# -------------------------
# Knowledge Distillation Loss
# -------------------------
class KDLoss(nn.Module):
    def __init__(self, T=3.0, alpha=0.5):
        super(KDLoss, self).__init__()
        self.T = T
        self.alpha = alpha
        self.kl_div = nn.KLDivLoss(reduction="batchmean")

    def forward(self, student_logits, teacher_logits, labels):
        soft_teacher = F.softmax(teacher_logits / self.T, dim=1)
        soft_student = F.log_softmax(student_logits / self.T, dim=1)
        kd_loss = self.kl_div(soft_student, soft_teacher) * (self.T ** 2)
        ce_loss = F.cross_entropy(student_logits, labels)
        return self.alpha * kd_loss + (1 - self.alpha) * ce_loss

# -------------------------
# Dataset & Weighted Sampler
# -------------------------
transform = transforms.Compose([
    transforms.RandomResizedCrop(64, scale=(0.8, 1.0)),
    transforms.RandomAffine(degrees=20, translate=(0.1, 0.1), shear=10),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

dataset = datasets.ImageFolder("dataset/", transform=transform)
val_split = int(0.2 * len(dataset))
train_set, val_set = torch.utils.data.random_split(dataset, [len(dataset)-val_split, val_split])

# Compute weights for oversampling minority classes
class_counts = np.zeros(len(dataset.classes))
for _, label in train_set:
    class_counts[label] += 1
class_weights = 1.0 / (class_counts + 1e-6)
sample_weights = [class_weights[label] for _, label in train_set]
sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_set), replacement=True)

train_loader = DataLoader(train_set, batch_size=32, sampler=sampler, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_set, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

# -------------------------
# Load Teacher
# -------------------------
teacher = mobilenet_v3_small(weights=None)
teacher.classifier[3] = nn.Linear(1024, len(dataset.classes))
teacher.load_state_dict(torch.load("student_fixed.pth", map_location="cuda"))
teacher = teacher.to("cuda").eval()

# -------------------------
# Train TinyCNNv4
# -------------------------
model = TinyCNNv4(num_classes=len(dataset.classes)).to("cuda")
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = KDLoss(T=3.0, alpha=0.5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

for epoch in range(50):
    model.train()
    running_loss = 0.0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to("cuda"), labels.to("cuda")
        optimizer.zero_grad()
        student_out = model(imgs)
        teacher_out = teacher(imgs).detach()
        loss = criterion(student_out, teacher_out, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    # Validation per class + overall + val loss
    model.eval()
    running_val_loss = 0.0
    correct = {i: 0 for i in range(len(dataset.classes))}
    total = {i: 0 for i in range(len(dataset.classes))}
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to("cuda"), labels.to("cuda")
            out = model(imgs)
            preds = torch.argmax(out, dim=1)
            val_loss_batch = F.cross_entropy(out, labels)
            running_val_loss += val_loss_batch.item()
            for p, l in zip(preds, labels):
                correct[l.item()] += (p == l).item()
                total[l.item()] += 1

    val_loss = running_val_loss / len(val_loader)
    val_acc = {dataset.classes[i]: correct[i]/total[i] if total[i]>0 else 0 for i in range(len(dataset.classes))}
    overall_correct = sum(correct.values())
    overall_total = sum(total.values())
    overall_acc = overall_correct / overall_total if overall_total > 0 else 0
    print(f"Epoch {epoch+1}, Train Loss: {running_loss/len(train_loader):.4f}, Val Loss: {val_loss:.4f}, Overall Val Acc: {overall_acc:.4f}, Per Class Val Acc: {val_acc}")

    scheduler.step(val_loss)

torch.save(model.state_dict(), "tinycnn_v4_1mb.pth")
print("✅ Training complete. Model saved as tinycnn_v4_1mb.pth")