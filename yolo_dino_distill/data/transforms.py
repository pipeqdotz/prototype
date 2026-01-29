import torch
import torchvision.transforms as T
import random

class BaseTransforms:
    def __init__(self, img_size=672):
        self.img_size = img_size
        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
        ])

    def __call__(self, img, target=None):
        return self.transform(img), target

class TrainTransforms:
    def __init__(self, img_size=672):
        self.img_size = img_size
        # Force direct resizing without preserving aspect ratio (no letterboxing)
        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
            T.ToTensor(),
        ])

    def __call__(self, img, target=None):
        return self.transform(img), target
