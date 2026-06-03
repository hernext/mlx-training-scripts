#!/usr/bin/env python3
"""train image classifier - was using this for product categorization"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import os
import json
from datetime import datetime

# TODO: move these to a config file or args
DATA_DIR = "/home/maulana/data/products/"  # FIXME: hardcoded path
BATCH_SIZE = 32
EPOCHS = 30
LR = 3e-4
NUM_WORKERS = 4
OUTPUT_DIR = "/home/maulana/models/"  # FIXME: another hardcoded path

def get_transforms():
    train = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train, val


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    train_t, val_t = get_transforms()
    
    train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), train_t)
    val_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "val"), val_t)
    
    num_classes = len(train_ds.classes)
    print(f"Found {num_classes} classes: {train_ds.classes}")
    
    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    model = models.resnet50(weights="DEFAULT")
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    best_acc = 0
    history = []
    
    for epoch in range(EPOCHS):
        # train
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
            
            if batch_idx % 50 == 0:
                print(f"  batch {batch_idx}/{len(train_loader)} loss: {loss.item():.4f}")
        
        train_acc = 100. * correct / total
        avg_loss = total_loss / len(train_loader)
        
        # validate
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, preds = outputs.max(1)
                val_correct += preds.eq(labels).sum().item()
                val_total += labels.size(0)
        
        val_acc = 100. * val_correct / val_total
        scheduler.step()
        
        history.append({
            "epoch": epoch + 1,
            "loss": avg_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
        })
        
        print(f"Epoch {epoch+1}/{EPOCHS} loss={avg_loss:.4f} train={train_acc:.2f}% val={val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_classifier.pth"))
            print(f"  -> new best: {val_acc:.2f}%")
    
    # save history
    with open(os.path.join(OUTPUT_DIR, "history.json"), "w") as f:
        json.dump(history, f)
    
    print(f"\nDone! Best accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    train()
