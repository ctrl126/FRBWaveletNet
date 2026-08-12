import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from .data_augment import FRBTransform, FRBDataset

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class SafeClamp:
    def __call__(self, x: torch.Tensor):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x)
        x = x.float()
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        return x.clamp_(0.0, 1.0)


# Data preprocessing
def get_frb_transforms(prob=0.3, brightness_range=0.15, contrast_range=0.15):

    train_transform = transforms.Compose([
        transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        FRBTransform(prob=prob, brightness_range=brightness_range),
        SafeClamp()
    ])

    val_transform = transforms.Compose([
        transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        SafeClamp()
    ])

    return train_transform, val_transform


def create_frb_data_loaders(data_dir, batch_size=32, train_ratio=0.7, val_ratio=0.15, num_workers=4, random_state=42, split_test=False, worker_init_fn=None):
    train_transform, val_transform = get_frb_transforms()
    test_transform = val_transform

    full_dataset = FRBDataset(data_dir=data_dir, transform=None)
    full_samples = full_dataset.samples
    indices = np.arange(len(full_samples))
    labels = [s[1] for s in full_samples]

    if split_test:
        test_ratio = 1.0 - train_ratio - val_ratio

        if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
            raise ValueError("The sum of the training, validation, and testing ratios is not equal to 1.")
        if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
            raise ValueError("The proportion of all datasets must be positive.")

        temp_ratio = val_ratio + test_ratio
        train_indices, temp_indices, train_labels, temp_labels = train_test_split(
            indices,
            labels,
            test_size=temp_ratio,
            random_state=random_state,
            stratify=labels
        )

        relative_test_ratio = test_ratio / temp_ratio
        val_indices, test_indices, _, _ = train_test_split(
            temp_indices,
            temp_labels,
            test_size=relative_test_ratio,
            random_state=random_state,
            stratify=temp_labels
        )

        train_samples = [full_samples[i] for i in train_indices]
        val_samples = [full_samples[i] for i in val_indices]
        test_samples = [full_samples[i] for i in test_indices]

        test_dataset = FRBDataset(samples=test_samples, transform=test_transform)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=worker_init_fn
        )

        print("Dataset split complete:")
        print(f"\tTraining set: {len(train_samples)} samples")
        print(f"\tValidation set: {len(val_samples)} samples")
        print(f"\tHeld-out simulated split: {len(test_samples)} samples")
        print("\tNote: the held-out simulated split is not used for reported testing.")

    else:
        test_ratio = 1.0 - train_ratio - val_ratio
        train_ratio = train_ratio + test_ratio
        if not np.isclose(train_ratio + val_ratio, 1.0):
            raise ValueError("When the test set is not split, the sum of the training and validation ratios must be 1.")
        if train_ratio <= 0 or val_ratio <= 0:
            raise ValueError("The ratio of training to validation sets must be positive.")


        train_indices, val_indices, train_labels, val_labels = train_test_split(
            indices,
            labels,
            test_size=val_ratio,
            random_state=random_state,
            stratify=labels,
        )

        train_samples = [full_samples[i] for i in train_indices]
        val_samples = [full_samples[i] for i in val_indices]

        test_loader = None

        print("Dataset split complete:")
        print(f"\tTraining set: {len(train_samples)} samples")
        print(f"\tValidation set: {len(val_samples)} samples")

    train_dataset = FRBDataset(samples=train_samples, transform=train_transform)
    val_dataset = FRBDataset(samples=val_samples, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn
    )

    return train_loader, val_loader, test_loader
