import os
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from model_registry import create_model
from utils.data_augment import FRBDataset
from utils.data_process import get_frb_transforms
from utils.train_and_eval_util import run_final_evaluation

CONFIG = {
    'model': 'wtnet',
    'num_classes': 2,
    'model_path': './results/wtnet_result/wtnet_frb_best.pth',

    'data_dir': './dataset/real_test_data',  # Real data directory
    'batch_size': 8,
    'num_workers': 0,

    'save_dir': './results/wtnet_result/real_result',
}


class FlipVertical:
    def __call__(self, x: torch.Tensor):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x)
        # x: [C,H,W] or [H,W]
        if x.dim() == 2:
            return torch.flip(x, dims=[0])      # H dimension
        elif x.dim() == 3:
            return torch.flip(x, dims=[-2])     # H dimension
        else:
            raise ValueError(f"Unexpected tensor shape: {tuple(x.shape)}")


def load_model_weights(model, model_path, device):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weight file not found: {model_path}")

    try:
        checkpoint = torch.load(model_path, map_location=device)

        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint

        model.load_state_dict(state_dict, strict=True)
        print(f"Successfully loaded model weights: {model_path}")

    except Exception as e:
        print(f"Failed to load model weights: {e}")
        raise

    return model


def evaluate_on_real_data(config, device):
    print("\n" + "=" * 60)
    print("Evaluation on real datasets")
    print("=" * 60)
    print(f"Model: {config['model']}")
    print(f"Checkpoint: {config['model_path']}")
    print(f"Data: {config['data_dir']}")
    print(f"Save path: {config['save_dir']}")
    print("=" * 60)

    # Create save directory
    os.makedirs(config['save_dir'], exist_ok=True)

    # Create model
    print("\nCreating Model...")
    model = create_model(
        config['model'],
        num_classes=config['num_classes']
    ).to(device)

    # Load model weights
    print("Loading model weights...")
    model = load_model_weights(model, config['model_path'], device)
    model.eval()

    # Prepare data
    print("\nLoading real data...")
    if not os.path.exists(config['data_dir']):
        raise FileNotFoundError(f"Data directory not found: {config['data_dir']}")

    _, val_transform = get_frb_transforms()
    real_transform = transforms.Compose([
        val_transform,
        FlipVertical(),
    ])
    real_dataset = FRBDataset(
        data_dir=config['data_dir'],
        transform=real_transform
    )

    if len(real_dataset) == 0:
        raise ValueError(f"No samples were found in the data directory: {config['data_dir']}")

    real_loader = DataLoader(
        real_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    print(f"Real dataset loaded: {len(real_dataset)} samples")

    # Count positive and negative samples
    labels = [label for _, label in real_dataset.samples]
    pos_samples = sum(labels)
    neg_samples = len(labels) - pos_samples
    print(f"  Positive samples(True): {pos_samples} ({100 * pos_samples / len(labels):.1f}%)")
    print(f"  Negative samples(False): {neg_samples} ({100 * neg_samples / len(labels):.1f}%)")

    # Evaluation
    print("\nStart evaluation...")
    run_final_evaluation(
        model=model,
        test_loader=real_loader,
        device=device,
        save_dir=config['save_dir'],
        class_names=['False', 'True']
    )

    print("\n" + "=" * 60)
    print("Evaluation finished!")
    print(f"The result has been saved to: {config['save_dir']}")
    print("=" * 60 + "\n")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if torch.cuda.is_available():
        print(f"Use GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Use CPU")

    try:
        evaluate_on_real_data(CONFIG, device)
    except Exception as e:
        print(f"\nError: {e}")
        raise


if __name__ == "__main__":
    main()
