import os
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn

from model_registry import create_model
from config_presets import TRAIN_PRESETS, merge_config
from utils.data_process import create_frb_data_loaders
from utils.train_and_eval_util import train_model

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

GLOBAL_SEED = 42

CONFIG = {
    'data_dir': './dataset/training_data',
    'batch_size': 32,
    'num_workers': 8,
    'train_ratio': 0.5,
    'val_ratio': 0.25,
    'split_test': True,

    'model': 'wtnet',
    'num_classes': 2,
    'in_channels': 1,

    'epochs': None,
    'lr': None,
    'weight_decay': None,
    'warmup_epochs': None,
    'use_focal_loss': False,
    'model_ema': None,

    'use_mixup': False,
    'mixup_alpha': 0.1,

    'save_dir': './results/wtnet_result',
    'seed': 42,
}


def worker_init_fn(worker_id):
    worker_seed = GLOBAL_SEED + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)

def set_seed(seed=42):
    global GLOBAL_SEED
    GLOBAL_SEED = seed

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    cudnn.deterministic = True
    cudnn.benchmark = True

    os.environ['PYTHONHASHSEED'] = str(seed)


def print_config(config):
    print(f"\n{'=' * 70}")
    print("Training configuration:")
    print(f"    Model: {config['model']}")
    print(f"    Data: {config['data_dir']}")
    print(f"    Batch size: {config['batch_size']}")
    print(f"    Workers: {config['num_workers']}")
    print(f"    Save path: {config['save_dir']}")
    print(f"    Random seed: {config['seed']}")
    print(f"{'=' * 70}\n")


def train_one_model(config, device, worker_init_fn=None):
    print("Loading data...")
    train_loader, val_loader, test_loader = create_frb_data_loaders(
        data_dir=config['data_dir'],
        batch_size=config['batch_size'],
        train_ratio=config['train_ratio'],
        val_ratio=config['val_ratio'],
        num_workers=config['num_workers'],
        worker_init_fn=worker_init_fn,
        split_test=config['split_test'],
    )

    print(f"Creating model: {config['model']}")
    model = create_model(
        config['model'],
        num_classes=config['num_classes'],
        in_channels=config['in_channels']
    )
    model = model.to(device)

    print("Start training...\n")
    trained_model = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config['epochs'],
        lr=config['lr'],
        weight_decay=config['weight_decay'],
        warmup_epochs=config['warmup_epochs'],
        use_focal_loss=config['use_focal_loss'],
        model_ema=config['model_ema'],
        model_name=config['model'],
        save_dir=config['save_dir'],
        device=device,
        use_mixup=config.get('use_mixup', False),
        mixup_alpha=config.get('mixup_alpha', 0.2),
    )

    return trained_model

def main():
    config = merge_config(
        base_config=CONFIG,
        preset_name=CONFIG['model'],
        preset_dict=TRAIN_PRESETS,
        overrides=None
    )

    worker_init_fn = set_seed(config['seed'])

    if torch.cuda.is_available():
        print(f"Use GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Use CPU")

    print_config(config)

    os.makedirs(config['save_dir'], exist_ok=True)

    trained_model = train_one_model(
        config=config,
        device=device,
        worker_init_fn=worker_init_fn
    )

    print("Training finished!")
    print(f"The model has been saved to: {config['save_dir']}")

    return trained_model



if __name__ == "__main__":
    main()

