#!/usr/bin/env python3
"""
Learning rate range test.
Based on the fastai implementation but simpler.

Usage:
    python lr_finder.py --data-dir /path/to/images --model resnet18

It trains for 1 epoch, sweeping LR from 1e-7 to 10, then plots the loss curve.
Pick the LR where loss is decreasing fastest (steepest slope).
"""

import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import argparse


def lr_range_test(model, train_loader, criterion, device,
                  lr_min=1e-7, lr_max=10, num_steps=200):
    """Run LR range test and return (lrs, losses)."""
    # save model state
    init_state = {k: v.clone() for k, v in model.state_dict().items()}

    optimizer = torch.optim.SGD(model.parameters(), lr=lr_min)
    lr_mult = (lr_max / lr_min) ** (1 / num_steps)

    lrs = []
    losses = []
    best_loss = float("inf")

    model.train()
    data_iter = iter(train_loader)
    step = 0

    while step < num_steps:
        try:
            inputs, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            inputs, labels = next(data_iter)

        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # stop if loss explodes
        if loss.item() > best_loss * 4:
            break

        if loss.item() < best_loss:
            best_loss = loss.item()

        loss.backward()
        optimizer.step()

        lrs.append(optimizer.param_groups[0]["lr"])
        losses.append(loss.item())

        # increase lr
        for pg in optimizer.param_groups:
            pg["lr"] *= lr_mult

        step += 1

    # restore model
    model.load_state_dict(init_state)

    return lrs, losses


def plot_lr_finder(lrs, losses, save_path="lr_finder.png"):
    """Plot the LR vs loss curve."""
    # smooth losses a bit
    window = 5
    smoothed = np.convolve(losses, np.ones(window)/window, mode="valid")
    lrs_smooth = lrs[:len(smoothed)]

    plt.figure(figsize=(10, 6))
    plt.semilogx(lrs_smooth, smoothed)
    plt.xlabel("Learning Rate")
    plt.ylabel("Loss")
    plt.title("LR Range Test")
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path)
    print(f"Plot saved to {save_path}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model", default="resnet18")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-plot", default="lr_finder.png")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    dataset = datasets.ImageFolder(args.data_dir, transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)

    if args.model == "resnet18":
        model = models.resnet18(weights="DEFAULT")
    elif args.model == "resnet50":
        model = models.resnet50(weights="DEFAULT")
    else:
        raise ValueError(f"Unknown model: {args.model}")

    model.fc = nn.Linear(model.fc.in_features, len(dataset.classes))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    lrs, losses = lr_range_test(model, loader, criterion, device)
    plot_lr_finder(lrs, losses, args.save_plot)

    print(f"\nCheck the plot: steepest downward slope = good LR")
    print(f"LR range tested: {lrs[0]:.2e} to {lrs[-1]:.2e}")
