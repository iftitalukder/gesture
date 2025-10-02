import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models import mobilenet_v3_large, mobilenet_v3_small

# KD Loss
class DebiasedKDLoss(nn.Module):
    def __init__(self, T=8.0, alpha=0.9, gamma=3.0):
        super().__init__()
        self.T, self.alpha, self.gamma = T, alpha, gamma
        self.kl_div = nn.KLDivLoss(reduction='batchmean')
    def forward(self, student_logits, teacher_logits, labels):
        soft_teacher = F.softmax(teacher_logits / self.T, dim=1)
        soft_student = F.log_softmax(student_logits / self.T, dim=1)
        kd_loss = self.kl_div(soft_student, soft_teacher) * (self.T ** 2)
        teacher_conf = torch.max(soft_teacher, dim=1)[0]
        kd_loss *= (1 / (teacher_conf + 1e-6)).mean()
        ce_loss = F.cross_entropy(student_logits, labels, reduction='none')
        focal_weight = (1 - F.softmax(student_logits, dim=1)[range(len(labels)), labels]) ** self.gamma
        ce_loss = (ce_loss * focal_weight).mean()
        return self.alpha * kd_loss + (1 - self.alpha) * ce_loss

# Dataset
transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.RandomRotation(30),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
dataset = datasets.ImageFolder('dataset/', transform=transform)

# Balance classes
class_counts = [201, 206, 201, 201, 204]  # From your output
weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
samples_weights = [weights[y] for _, y in dataset.samples]
train_sampler = WeightedRandomSampler(samples_weights, len(samples_weights), replacement=True)
indices = list(range(len(dataset)))
val_split = int(0.2 * len(dataset))
train_idx, val_idx = indices[val_split:], indices[:val_split]
train_loader = DataLoader(dataset, batch_size=32, sampler=train_sampler)
val_loader = DataLoader(dataset, batch_size=32, shuffle=False)

# Load models
teacher = mobilenet_v3_large(weights=None).to('cuda')
teacher.classifier = nn.Sequential(
    nn.Linear(960, 1280),
    nn.Hardswish(),
    nn.Dropout(p=0.2, inplace=True),
    nn.Linear(1280, 5)
).to('cuda')
teacher.load_state_dict(torch.load('teacher_g.pth', map_location='cuda'))
teacher.eval()
student = mobilenet_v3_small(weights='IMAGENET1K_V1').to('cuda')
student.classifier = nn.Sequential(
    nn.Linear(576, 1024),
    nn.Hardswish(),
    nn.Dropout(p=0.2, inplace=True),
    nn.Linear(1024, 5)
).to('cuda')
student.train()

# Train
optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
criterion = DebiasedKDLoss()
for epoch in range(20):
    student.train()
    running_loss = 0.0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to('cuda'), labels.to('cuda')
        optimizer.zero_grad()
        teacher_out = teacher(imgs).detach()
        student_out = student(imgs)
        loss = criterion(student_out, teacher_out, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    student.eval()
    correct = {i: 0 for i in range(5)}
    total = {i: 0 for i in range(5)}
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to('cuda'), labels.to('cuda')
            out = student(imgs)
            preds = torch.argmax(out, dim=1)
            for p, l in zip(preds, labels):
                correct[l.item()] += (p == l).item()
                total[l.item()] += 1
    print(f'Epoch {epoch+1}, Loss: {running_loss/len(train_loader):.4f}')
    print("Val Acc:", {dataset.classes[i]: correct[i]/total[i] for i in range(5)})
torch.save(student.state_dict(), 'student_fixed.pth')