import torch
import torchvision.models as models
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

train_dataset = datasets.ImageFolder("dataset/train", transform=transform)
val_dataset = datasets.ImageFolder("dataset/val", transform=transform)
test_dataset = datasets.ImageFolder("dataset/test", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
features = model.fc.in_features
model.fc = nn.Linear(features, len(train_dataset.classes))
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 10
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct, total = 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    avg_train_loss = running_loss / len(train_loader)
    train_accuracy = 100 * correct / total
    print(f"Epoch {epoch+1}/{epochs}")
    print(f"Loss: {avg_train_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%")

    model.eval()
    val_correct, val_total = 0, 0
    val_loss = 0.0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    avg_val_loss = val_loss / len(val_loader)
    val_accuracy = 100 * val_correct / val_total
    print(f"Validation Loss: {avg_val_loss:.4f}, Validation Accuracy: {val_accuracy:.2f}%")

torch.save(model.state_dict(), "models/resnet_model.pth")

def test_model(model,dataloader,device,class_names):
    CM = np.zeros((5,5), dtype=int)
    model.eval()
    with torch.no_grad():
        for images,labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs.data, 1)
            CM += confusion_matrix(labels.cpu(), preds.cpu(),labels=[0,1,2,3,4])

        acc = np.sum(np.diag(CM)/np.sum(CM))
        print('\nTestset Accuracy(mean): %f %%' % (100 * acc))
        print(f"\nConfusion Matirx:\n{CM}")

        for i in range(5):   
            tp = CM[i][i] 
            fp = np.sum(CM[:,i]) - tp
            fn = np.sum(CM[i,:]) - tp
            tn = np.sum(CM) - (tp+fp+fn)

            class_accuracy = (tp + tn) / np.sum(CM)
            sensitivity = tp/(tp+fn)
            specificity = tn / (tn + fp)
            precision = tp/(tp+fp)
        
            print(f"\nClass:{class_names[i]}\n")
            print(f"Accuracy: {class_accuracy * 100:.2f}%")
            print(f"Sensitivity:{sensitivity*100:.2f}%")
            print(f"Specificity:{specificity*100:.2f}%")
            print(f"Precision:{precision*100:.2f}%")
            print(f"F1:{(2*sensitivity*precision)/(sensitivity+precision)*100:.2f}%")
                
    return acc, CM

class_names = test_dataset.classes
acc, cm = test_model(model, test_loader, device, class_names)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap="Blues")
plt.xticks(rotation=90)  
plt.tight_layout()      
plt.savefig("confusion_matrix.png")
plt.show()