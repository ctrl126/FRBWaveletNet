import os
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image


def data_normalize(data):
    return np.asarray(data, dtype=np.float32)


class FRBDataset(Dataset):
    def __init__(self, data_dir=None, samples=None, transform=None):
        self.transform = transform
        self.samples = samples if samples is not None else []

        if samples is not None:
            self.samples = samples
        elif data_dir is not None:
            true_dir = os.path.join(data_dir, 'True')
            if os.path.exists(true_dir):
                for filename in os.listdir(true_dir):
                    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.npy')):
                        self.samples.append((os.path.join(true_dir, filename), 1))

            false_dir = os.path.join(data_dir, 'False')
            if os.path.exists(false_dir):
                for filename in os.listdir(false_dir):
                    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.npy')):
                        self.samples.append((os.path.join(false_dir, filename), 0))

            print(f"Dataset loading complete: Positive samples {sum(1 for _, label in self.samples if label == 1)}, "
                  f" Negative samples {sum(1 for _, label in self.samples if label == 0)}")
        else:
            raise ValueError("data_dir or samples must be provided")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image, label = self._load_single_sample(idx)

        # Application data augmentation
        if self.transform:
            image = self.transform(image)

        return image, label

    # Load a single sample and normalize it (returns a Tensor).
    def _load_single_sample(self, idx):
        img_path, label = self.samples[idx]

        if img_path.lower().endswith('.npy'):
            raw_data = np.load(img_path).astype(np.float32)
            processed_data = data_normalize(raw_data)
            image = torch.from_numpy(processed_data).unsqueeze(0)
        else:
            image = Image.open(img_path).convert('L')
            image = transforms.ToTensor()(image)

        return image, label


# Data Augmentation
class FRBTransform:
    def __init__(self, prob=0.5, brightness_range=0.15):
        self.prob = prob
        self.brightness_range = brightness_range

    def __call__(self, image):
        # Brightness and contrast
        if torch.rand(1).item() < self.prob:
            image = TF.adjust_brightness(image, 1.0 + (torch.rand(1).item() - 0.5) * 2 * self.brightness_range)

        # Time axis translation
        if torch.rand(1).item() < self.prob:
            shift_x = int((torch.rand(1).item() - 0.5) * 2 * image.shape[-1] * 0.2)
            image = torch.roll(image, shifts=shift_x, dims=-1)

        # Shearing - Simulating tiny DM deviations
        if torch.rand(1).item() < self.prob:
            shear_deg = (torch.rand(1).item() * 2 - 1) * 2.0  # Limited to +/- 2 degrees
            image = TF.affine(image, angle=0, translate=[0, 0], scale=1.0, shear=[shear_deg, 0])

        return image
