# Training settings
TRAIN_PRESETS = {
    'wtnet': {
        'epochs': 30,
        'lr': 1e-4,
        'weight_decay': 5e-4,
        'warmup_epochs': 3,
        'use_focal_loss': False,
    }
}

def merge_config(base_config: dict, preset_name: str, preset_dict: dict, overrides: dict = None) -> dict:
    config = base_config.copy()

    if preset_name in preset_dict:
        for key, value in preset_dict[preset_name].items():
            if key not in config or config[key] is None:
                config[key] = value

    if overrides:
        config.update(overrides)

    return config
