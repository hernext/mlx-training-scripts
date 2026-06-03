# FIXME: color jitter seems broken with certain input sizes
# haven't figured out why yet

"""Custom augmentations for training. Some of these are experimental."""

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as F
import random
import numpy as np


class RandomCutout:
    """Randomly cut out a square region and fill with mean."""
    def __init__(self, size=16, p=0.5):
        self.size = size
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        _, h, w = img.shape
        y = random.randint(0, h - self.size)
        x = random.randint(0, w - self.size)
        img = img.clone()
        img[:, y:y+self.size, x:x+self.size] = img.mean()
        return img


class GridMask:
    """Grid-based masking augmentation. Good for classification tasks."""
    def __init__(self, d_range=(64, 128), ratio=0.6, p=0.5):
        self.d_range = d_range
        self.ratio = ratio
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        _, h, w = img.shape
        d = random.randint(*self.d_range)
        l = int(d * self.ratio)

        # random offset
        st_h = random.randint(0, d)
        st_w = random.randint(0, d)

        mask = torch.ones_like(img)
        for i in range(st_h, h, d):
            for j in range(st_w, w, d):
                y_end = min(i + l, h)
                x_end = min(j + l, w)
                mask[:, i:y_end, j:x_end] = 0

        return img * mask


def get_train_augmentation(image_size=224):
    """Standard augmentation pipeline I use for image classification."""
    return T.Compose([
        T.RandomResizedCrop(image_size, scale=(0.5, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(p=0.2),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        T.RandomGrayscale(p=0.1),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        RandomCutout(size=24, p=0.3),
    ])
