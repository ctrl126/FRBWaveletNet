# FRBWaveletNet

Implementation of:

**Fast Radio Burst Classification on Dispersed Dynamic Spectra Using a Wavelet-based Convolutional Network**

FRBWaveletNet is a wavelet-enhanced convolutional network for image-level FRB/non-FRB classification directly on dispersed dynamic spectra without dedispersion preprocessing.

## Repository Structure

```text
FRBWaveletNet/
├── data_gen/
│   ├── noise_gen.py
│   ├── sim_data_gen.py
│   └── utils.py
├── dataset/
│   └── training_data/
│       ├── False/
│       └── True/
├── model/
│   ├── wavelet.py
│   ├── wrm.py
│   └── wtnet.py
├── results/
│   └── wtnet_result/
├── utils/
│   ├── data_augment.py
│   ├── data_process.py
│   └── train_and_eval_util.py
├── config_presets.py
├── evaluate_real.py
├── model_registry.py
├── training.py
├── fits_sliding_infer_CAM.py
├── fil_sliding_infer_CAM.py
├── README.md
└── LICENSE
```

## Simulated Data Generation

Simulated FRB and non-FRB dynamic spectra are generated using the scripts in `data_gen/`.

Run:

```bash
python -m sim_data_gen.py
```

Generated samples are stored in:

```text
dataset/training_data/
├── True/
└── False/
```

Simulation parameters can be adjusted in `data_gen/sim_data_gen.py`.

## Training

Run:

```bash
python training.py
```

Training settings and model configurations are defined in:

```text
training.py
config_presets.py
```

## Evaluation

Prepare the real FAST samples in separate FRB and non-FRB directories according to the data-loading configuration in `evaluate_real.py`.

Then run:

```bash
python evaluate_real.py
```

The pretrained checkpoint is loaded from:

```text
results/wtnet_result/
```

## Sliding-window Inference

For longer FAST observation segments, FRBWaveletNet can be applied using sliding-window inference.

For PSRFITS data:

```bash
python fits_sliding_infer_CAM.py /path/to/observation.fits --checkpoint results/wtnet_result/wtnet_frb_best.pth
```

For SIGPROC filterbank data:

```bash
python fil_sliding_infer_CAM.py /path/to/observation.fil --checkpoint results/wtnet_result/wtnet_frb_best.pth
```

Please modify the input paths and inference parameters according to the observation being analyzed.

## Pretrained Model

The pretrained FRBWaveletNet checkpoint is archived on Zenodo.

The checkpoint can be downloaded from:

**Zenodo:** *DOI/link will be added after the software archive is published.*

After downloading, place the checkpoint at:

```text
results/wtnet_result/wtnet_frb_best.pth
```

The evaluation and sliding-window inference scripts use this checkpoint path by default.

## Data Availability

The repository does not distribute the original FAST observational data.

The observational datasets and their corresponding references are described in the paper.

The simulated training data can be generated using the scripts provided in `data_gen/`.

## Acknowledgements

The simulation data generation implementation in `data_gen/sim_data_gen.py` is adapted from the **RaSPDAM** project:

https://github.com/zhejianglab/RaSPDAM

The original RaSPDAM project is distributed under the Apache License, Version 2.0. The corresponding code has been modified for the FRBWaveletNet simulation pipeline.

## License

FRBWaveletNet is released under the **Apache License 2.0**.

See the `LICENSE` file for details.
