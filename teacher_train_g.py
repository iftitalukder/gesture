import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models import mobilenet_v3_large

# Dataset with Augmentation
transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.RandomRotation(30),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
dataset = datasets.ImageFolder('dataset/', transform=transform)

# Balance classes
class_counts = [201, 206, 201, 201, 204]  # From your output
weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
samples_weights = [weights[y] for _, y in dataset.samples]
train_sampler = WeightedRandomSampler(samples_weights, len(samples_weights), replacement=True)

# Split dataset
indices = list(range(len(dataset)))
val_split = int(0.2 * len(dataset))
train_idx, val_idx = indices[val_split:], indices[:val_split]
train_loader = DataLoader(dataset, batch_size=32, sampler=train_sampler)
val_loader = DataLoader(dataset, batch_size=32, shuffle=False)

# Load Teacher
teacher = mobilenet_v3_large(weights='IMAGENET1K_V2').to('cuda')
teacher.classifier = nn.Sequential(
    nn.Linear(960, 1280),
    nn.Hardswish(),
    nn.Dropout(p=0.2, inplace=True),
    nn.Linear(1280, 5)
).to('cuda')

# Train
optimizer = optim.Adam(teacher.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss(weight=torch.tensor([2.0, 2.0, 1.0, 1.0, 1.0]).to('cuda'))  # Boost hello, help
for epoch in range(15):  # Extended to ensure convergence
    teacher.train()
    running_loss = 0.0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to('cuda'), labels.to('cuda')
        optimizer.zero_grad()
        out = teacher(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    # Validation
    teacher.eval()
    correct = {i: 0 for i in range(5)}
    total = {i: 0 for i in range(5)}
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to('cuda'), labels.to('cuda')
            out = teacher(imgs)
            preds = torch.argmax(out, dim=1)
            for p, l in zip(preds, labels):
                correct[l.item()] += (p == l).item()
                total[l.item()] += 1
    print(f'Epoch {epoch+1}, Loss: {running_loss/len(train_loader):.4f}')
    print("Val Acc:", {dataset.classes[i]: correct[i]/total[i] for i in range(5)})

# Save
torch.save(teacher.state_dict(), 'teacher_g.pth')