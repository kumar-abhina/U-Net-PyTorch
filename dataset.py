import random

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode


class MaterialDataset(Dataset):
    """Photos and masks of the Flickr Material Database, resized to size x size."""

    def __init__(self, image_paths, mask_paths, size=256, augment=False):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.size = [size, size]
        self.augment = augment

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = Image.open(self.image_paths[index]).convert("RGB")
        mask = Image.open(self.mask_paths[index]).convert("L")
        image = TF.resize(image, self.size)
        mask = TF.resize(mask, self.size, InterpolationMode.NEAREST)
        # The photo and its mask must be flipped together
        if self.augment and random.random() < 0.5:
            image, mask = TF.hflip(image), TF.hflip(mask)
        mask = torch.from_numpy(np.array(mask) > 127).float().unsqueeze(0)
        return TF.to_tensor(image), mask
