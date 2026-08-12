#!/usr/bin/env python3
import argparse
import csv
import os
import struct

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize

import matplotlib.pyplot as plt
import torch.nn.functional as F

from pathlib import Path

import numpy as np

from model_registry import create_model


DEFAULT_WINDOW_S = 1.0
DEFAULT_STEP_S = 0.5
DEFAULT_START_FREQ_MHZ = 1000.0
DEFAULT_END_FREQ_MHZ = 1500.0
DEFAULT_BASEBAND_STD = 1.0
DEFAULT_SCALING = 1.0
DEFAULT_FREQ_TRIM_MULTIPLE = 20

_SIGPROC_INT_KEYS = {"telescope_id", "machine_id", "data_type", "barycentric", "pulsarcentric", "nbits", "nsamples", "nchans", "nifs", "nbeams", "ibeam", "nbins", "npuls", "signed", "sumifs"}
_SIGPROC_DOUBLE_KEYS = {"az_start", "za_start", "src_raj", "src_dej", "tstart", "tsamp", "period", "fch1", "foff", "refdm"}
_SIGPROC_STRING_KEYS = {"rawdatafile", "source_name"}


def _read_sigproc_string(handle):
    raw_length = handle.read(4)
    if len(raw_length) != 4:
        raise EOFError("Unexpected end of SIGPROC header")
    length = struct.unpack("<i", raw_length)[0]
    if length < 0 or length > 1024 * 1024:
        raise ValueError("Invalid SIGPROC header string length: {}".format(length))
    raw_value = handle.read(length)
    if len(raw_value) != length:
        raise EOFError("Unexpected end of SIGPROC header string")
    return raw_value.decode("ascii", "replace")


def read_sigproc_header(fil_path):
    """Read SIGPROC header fields."""
    header = {}
    with open(fil_path, "rb") as handle:
        if _read_sigproc_string(handle) != "HEADER_START":
            raise ValueError("{} is not a SIGPROC filterbank file".format(fil_path))
        while True:
            key = _read_sigproc_string(handle)
            if key == "HEADER_END":
                break
            if key in _SIGPROC_STRING_KEYS:
                value = _read_sigproc_string(handle)
            elif key in _SIGPROC_INT_KEYS:
                raw_value = handle.read(4)
                if len(raw_value) != 4:
                    raise EOFError("Unexpected end of SIGPROC header value")
                value = struct.unpack("<i", raw_value)[0]
            elif key in _SIGPROC_DOUBLE_KEYS:
                raw_value = handle.read(8)
                if len(raw_value) != 8:
                    raise EOFError("Unexpected end of SIGPROC header value")
                value = struct.unpack("<d", raw_value)[0]
            else:
                raise ValueError("Unsupported SIGPROC header key {!r}. Please convert this FIL with a standard SIGPROC header.".format(key))
            
            header[key] = value
        header_size = handle.tell()
    return header, header_size


class PackedBitFilterbank:
    def __init__(self, fil_path, header_size, nsamples, nifs, nchan, bitorder="big"):
        self.fil_path = Path(fil_path)
        self.header_size = int(header_size)
        self.shape = (int(nsamples), int(nifs), int(nchan))
        self.bitorder = bitorder
        data_bytes = os.path.getsize(self.fil_path) - self.header_size
        if data_bytes == 0:
            self._packed = np.empty(0, dtype=np.uint8)
        else:
            self._packed = np.memmap(
                self.fil_path,
                mode="r",
                dtype=np.uint8,
                offset=self.header_size,
                shape=(data_bytes,),
            )

    def read(self, start_sample, sample_count, channel_indices):
        """Unpack the bytes touched by one requested time window."""
        values_per_spectrum = self.shape[1] * self.shape[2]
        first_bit = int(start_sample) * values_per_spectrum
        value_count = int(sample_count) * values_per_spectrum
        byte_start = first_bit // 8
        bit_offset = first_bit % 8
        byte_stop = (first_bit + value_count + 7) // 8
        packed = np.asarray(self._packed[byte_start:byte_stop], dtype=np.uint8)
        unpacked = np.unpackbits(packed, bitorder=self.bitorder)
        values = unpacked[bit_offset : bit_offset + value_count]
        if values.size != value_count:
            raise RuntimeError("Short packed-bit FIL read at sample {}".format(start_sample))
        values = values.reshape(sample_count, self.shape[1], self.shape[2])
        selected = values[:, :, channel_indices].astype(np.float32, copy=False)
        return np.mean(selected, axis=1)

    def close(self):
        mmap = getattr(self._packed, "_mmap", None)
        if mmap is not None:
            mmap.close()


def open_filterbank(fil_path, bitorder="big"):
    """Open FIL as (time, IF, frequency)."""
    header, header_size = read_sigproc_header(fil_path)
    for required_key in ("nchans", "nbits", "tsamp", "fch1", "foff"):
        if required_key not in header:
            raise ValueError("Missing required SIGPROC header key: {}".format(required_key))

    nchan = int(header["nchans"])
    nifs = int(header.get("nifs", 1))
    nbits = int(header["nbits"])
    signed = int(header.get("signed", 0))
    if nchan <= 0 or nifs <= 0:
        raise ValueError("nchans and nifs must both be positive")
    if bitorder not in ("big", "little"):
        raise ValueError("bitorder must be 'big' or 'little'")
    if nbits == 1:
        dtype = None
    elif nbits == 8:
        dtype = np.int8 if signed else np.uint8
    elif nbits == 16:
        dtype = np.dtype("<i2") if signed else np.dtype("<u2")
    elif nbits == 32:
        dtype = np.dtype("<f4")
    elif nbits == 64:
        dtype = np.dtype("<f8")
    else:
        raise ValueError("Only 1/8/16/32/64-bit FIL data are supported; got {} bits".format(nbits))

    data_bytes = os.path.getsize(fil_path) - header_size
    if data_bytes < 0:
        raise ValueError("FIL header extends beyond the end of the file")
    if nbits == 1:
        values_per_spectrum = nchan * nifs
        available_bits = data_bytes * 8
        declared_nsamples = int(header.get("nsamples", 0))
        if declared_nsamples > 0:
            required_bits = declared_nsamples * values_per_spectrum
            padding_bits = available_bits - required_bits
            if padding_bits < 0 or padding_bits >= 8:
                raise ValueError("1-bit FIL size is inconsistent with header nsamples/nchans/nifs")
            nsamples = declared_nsamples
        else:
            nsamples, trailing_bits = divmod(
                available_bits, values_per_spectrum
            )
            if trailing_bits >= 8:
                raise ValueError("1-bit FIL ends with an incomplete spectrum; add a valid nsamples header or repair the file")
            
        data = PackedBitFilterbank(
            fil_path,
            header_size,
            nsamples,
            nifs,
            nchan,
            bitorder=bitorder,
        )
    else:
        bytes_per_spectrum = nchan * nifs * np.dtype(dtype).itemsize
        if data_bytes % bytes_per_spectrum != 0:
            raise ValueError("FIL data size is inconsistent with nchans/nifs/nbits")
        nsamples = data_bytes // bytes_per_spectrum
        if nsamples == 0:
            data = np.empty((0, nifs, nchan), dtype=dtype)
        else:
            data = np.memmap(
                fil_path,
                mode="r",
                dtype=dtype,
                offset=header_size,
                shape=(nsamples, nifs, nchan),
                order="C",
            )
    frequencies = (
        float(header["fch1"])
        + np.arange(nchan, dtype=np.float64) * float(header["foff"])
    )
    return header, data, frequencies


def choose_frequency_channels(frequencies, requested_start, requested_end, trim_multiple=1):
    """Select FIL channels."""
    frequencies = np.asarray(frequencies, dtype=np.float64)
    requested_low, requested_high = sorted(
        (float(requested_start), float(requested_end))
    )
    if frequencies.size == 0:
        raise ValueError("The FIL contains no frequency channels")
    if frequencies.size > 1:
        channel_width = abs(float(np.median(np.diff(frequencies))))
    else:
        channel_width = 0.0
    half_channel = 0.5 * channel_width
    valid_edge_low = float(np.min(frequencies) - half_channel)
    valid_edge_high = float(np.max(frequencies) + half_channel)
    if requested_high < valid_edge_low or requested_low > valid_edge_high:
        raise ValueError(
            "The requested frequency range {:.12g}-{:.12g} MHz does not overlap "
            "the FIL range {:.12g}-{:.12g} MHz.".format(
                requested_low,
                requested_high,
                np.min(frequencies),
                np.max(frequencies),
            )
        )

    tolerance = max(channel_width * 1.0e-6, 1.0e-9)
    mask = (
        (frequencies >= requested_low - half_channel - tolerance)
        & (frequencies <= requested_high + half_channel + tolerance)
    )
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        raise ValueError("No frequency channels were selected")
    indices = indices[np.argsort(frequencies[indices])]

    trim_multiple = int(trim_multiple)
    if trim_multiple <= 0:
        raise ValueError("frequency trim multiple must be positive")
    remainder = indices.size % trim_multiple
    if remainder:
        original_count = indices.size
        trim_left = remainder // 2
        trim_right = remainder - trim_left
        indices = indices[trim_left : original_count - trim_right]
        print(
            "Warning: selected {} channels; trimmed {} edge channels so the "
            "count is divisible by {}.".format(original_count, remainder, trim_multiple)
        )
    if indices.size == 0:
        raise ValueError(
            "Frequency trim multiple is larger than the selected channel count"
        )

    selected_freqs = frequencies[indices]
    if requested_low < valid_edge_low or requested_high > valid_edge_high:
        print(
            "Warning: requested {:.12g}-{:.12g} MHz reaches beyond the channel "
            "centres; using available centres {:.12g}-{:.12g} MHz.".format(
                requested_low,
                requested_high,
                np.min(selected_freqs),
                np.max(selected_freqs),
            )
        )
    return indices, selected_freqs


def compute_window_starts(total_samples, window_samples, step_samples):
    """Return standard starts and final start aligned to the file end."""
    for name, value in (("total_samples", total_samples), ("window_samples", window_samples), ("step_samples", step_samples)):
        if int(value) != value or value < 0:
            raise ValueError("{} must be a non-negative integer".format(name))
        
    total_samples = int(total_samples)
    window_samples = int(window_samples)
    step_samples = int(step_samples)
    if window_samples == 0 or step_samples == 0:
        raise ValueError("window_samples and step_samples must be positive")
    if total_samples == 0:
        return []
    if total_samples <= window_samples:
        return [0]
    starts = list(range(0, total_samples - window_samples + 1, step_samples))
    final_start = total_samples - window_samples
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def flat(data, mean=None, std=None, scaling=1.0):
    data = np.asarray(data, dtype=np.float64)
    if mean is None:
        mean = np.mean(data)
    if std is None:
        std = np.std(data)
    vmin = mean - 1.5 * std * scaling
    vmax = mean + 3.0 * std * scaling
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        return np.zeros_like(data)
    data_clipped = np.clip(data, vmin, vmax)
    return (data_clipped - vmin) / (vmax - vmin)


def preprocess_window(data, baseband_std=DEFAULT_BASEBAND_STD, scaling=DEFAULT_SCALING):
    """Sliding-inference preprocessing."""
    dataI = np.ascontiguousarray(data.T).T
    dataI = np.fliplr(dataI)
    length, width = dataI.shape
    if length == 0 or width == 0:
        raise ValueError("Cannot preprocess an empty time-frequency window")

    time_downsample = max(1, length // 512)
    freq_downsample = max(1, width // 512)
    new_length = (length // time_downsample) * time_downsample
    new_width = (width // freq_downsample) * freq_downsample
    data_trimmed = dataI[:new_length, :new_width]
    current_h, current_w = data_trimmed.shape
    data_after_f_downsample = data_trimmed.reshape(current_h, current_w // freq_downsample, freq_downsample).sum(axis=2)
    current_h, current_w = data_after_f_downsample.shape
    dataRaw = data_after_f_downsample.reshape(current_h // time_downsample, time_downsample, current_w).sum(axis=1)

    dataFGraw = (dataRaw.astype(np.float64) - dataRaw.mean(axis=0).transpose().astype(np.int64))

    baseline_dataraw = np.sum(dataRaw, axis=0).astype(np.float64)
    baseline_max = np.max(baseline_dataraw)
    if np.isfinite(baseline_max) and baseline_max != 0:
        data_bandpass = baseline_dataraw / baseline_max
    else:
        data_bandpass = np.zeros_like(baseline_dataraw)
    bandpass_mean = np.mean(data_bandpass)
    bandpass_std = np.std(data_bandpass)
    mask_channels = np.flatnonzero(
        (data_bandpass >= baseband_std * bandpass_std + bandpass_mean)
        | (data_bandpass <= -baseband_std * bandpass_std + bandpass_mean)
    )

    data_for_stats = dataFGraw.copy()
    data_for_stats[:, mask_channels] = np.nan
    finite_values = data_for_stats[np.isfinite(data_for_stats)]
    if finite_values.size:
        ref_max = float(np.max(finite_values))
    else:
        ref_max = float(np.max(dataRaw))
    if not np.isfinite(ref_max) or ref_max == 0:
        ref_max = 1.0

    dataPow = np.exp(dataFGraw / ref_max + 1)
    data_clean_for_stats = np.exp(data_for_stats / ref_max + 1)
    stats_mean = np.nanmean(data_clean_for_stats)
    stats_std = np.nanstd(data_clean_for_stats)
    dataPow = flat(dataPow, mean=stats_mean, std=stats_std, scaling=scaling)
    return dataPow.T.astype(np.float32)


def read_window(fil_data, start_sample, sample_count, channel_indices):
    """Read one bounded FIL window and average multiple IFs."""
    stop_sample = start_sample + sample_count
    if start_sample < 0 or stop_sample > fil_data.shape[0]:
        raise IndexError(
            "Window [{}, {}) is outside FIL sample range [0, {})".format(
                start_sample, stop_sample, fil_data.shape[0]
            )
        )
    if isinstance(fil_data, PackedBitFilterbank):
        return fil_data.read(start_sample, sample_count, channel_indices)
    
    selected = np.asarray(
        fil_data[start_sample:stop_sample, :, :][:, :, channel_indices],
        dtype=np.float32,
    )
    if selected.shape[0] != sample_count:
        raise RuntimeError("Short FIL read at sample {}".format(start_sample))
    return np.mean(selected, axis=1)


def load_model(checkpoint_path, device):
    """Load checkpoint."""

    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint.get(
        "model_state_dict",
        checkpoint.get("state_dict", checkpoint),
    )

    model = create_model("wtnet", num_classes=2, in_channels=1).to(device)

    if state and all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: value for key, value in state.items()}

    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def test_transform(image):
    """Resize."""

    image = resize(
        image,
        [512, 512],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    ).float()
    image = torch.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
    return image.clamp_(0.0, 1.0)


def resize_full_sweep(image, width):
    """Resize the full observation to H=512 and W=512 per second."""

    image = resize(
        image,
        [512, width],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    ).float()
    image = torch.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
    return image.clamp_(0.0, 1.0)


def build_full_sweep(fil_data, total_samples, tsamp, channel_indices, baseband_std=DEFAULT_BASEBAND_STD, scaling=DEFAULT_SCALING):
    """Process the continuous full observation."""

    channel_count = len(channel_indices)
    freq_downsample = max(1, channel_count // 512)
    usable_channels = (channel_count // freq_downsample) * freq_downsample
    time_downsample = max(1, int(round(1.0 / (tsamp * 512))))
    usable_samples = (total_samples // time_downsample) * time_downsample
    chunk_samples = time_downsample * 512

    dataRaw = np.empty(
        (
            usable_samples // time_downsample,
            usable_channels // freq_downsample,
        ),
        dtype=np.float64,
    )

    for start_sample in range(0, usable_samples, chunk_samples):
        sample_count = min(chunk_samples, usable_samples - start_sample)
        raw = read_window(
            fil_data,
            start_sample,
            sample_count,
            channel_indices,
        )
        raw = np.fliplr(np.ascontiguousarray(raw.T).T)[:, :usable_channels]
        raw = raw.reshape(
            sample_count,
            usable_channels // freq_downsample,
            freq_downsample,
        ).sum(axis=2)

        time_start = start_sample // time_downsample
        time_count = sample_count // time_downsample
        dataRaw[time_start : time_start + time_count] = raw.reshape(
            time_count,
            time_downsample,
            usable_channels // freq_downsample,
        ).sum(axis=1)

    dataFGraw = (dataRaw.astype(np.float64) - dataRaw.mean(axis=0).transpose().astype(np.int64))

    baseline_dataraw = np.sum(dataRaw, axis=0).astype(np.float64)
    baseline_max = np.max(baseline_dataraw)
    if np.isfinite(baseline_max) and baseline_max != 0:
        data_bandpass = baseline_dataraw / baseline_max
    else:
        data_bandpass = np.zeros_like(baseline_dataraw)

    bandpass_mean = np.mean(data_bandpass)
    bandpass_std = np.std(data_bandpass)
    mask_channels = np.flatnonzero(
        (data_bandpass >= baseband_std * bandpass_std + bandpass_mean)
        | (data_bandpass <= -baseband_std * bandpass_std + bandpass_mean)
    )

    data_for_stats = dataFGraw.copy()
    data_for_stats[:, mask_channels] = np.nan
    finite_values = data_for_stats[np.isfinite(data_for_stats)]
    if finite_values.size:
        ref_max = float(np.max(finite_values))
    else:
        ref_max = float(np.max(dataRaw))
    if not np.isfinite(ref_max) or ref_max == 0:
        ref_max = 1.0

    dataPow = np.exp(dataFGraw / ref_max + 1)
    data_clean_for_stats = np.exp(data_for_stats / ref_max + 1)
    dataPow = flat(
        dataPow,
        mean=np.nanmean(data_clean_for_stats),
        std=np.nanstd(data_clean_for_stats),
        scaling=scaling,
    )

    width = max(1, int(round(total_samples * tsamp * 512)))
    return resize_full_sweep(
        torch.from_numpy(dataPow.T.astype(np.float32)).unsqueeze(0),
        width,
    )


def predict_with_cam(model, batch, threshold):
    """Predict and compute CAM for the stage4 -> GAP -> Linear head."""

    captured = {}
    handle = model.stage4.register_forward_hook(
        lambda _module, _inputs, output: captured.update(feature=output)
    )
    try:
        logits = model(batch)
    finally:
        handle.remove()

    probs = F.softmax(logits, dim=1)
    targets = (probs[:, 1] >= threshold).long()
    weights = model.classifier[-1].weight[targets]
    cams = torch.einsum("bc,bchw->bhw", weights, captured["feature"])
    cams = F.relu(cams).unsqueeze(1)
    cams = F.interpolate(cams, size=(512, 512), mode="bilinear", align_corners=False)
    cams -= cams.amin(dim=(2, 3), keepdim=True)
    cams /= cams.amax(dim=(2, 3), keepdim=True).clamp_min(1e-12)
    return probs.cpu().numpy(), cams[:, 0].cpu().numpy()


def make_overlay(base_gray, cam_map, alpha_scale=0.55):

    base = np.clip(np.asarray(base_gray, dtype=np.float32), 0.0, 1.0)
    cam = np.asarray(cam_map, dtype=np.float32)

    base_rgb = plt.get_cmap("viridis")(base)[..., :3].astype(np.float32)
    vmax = max(float(np.max(np.abs(cam))), 1e-8)
    color = plt.get_cmap("RdBu_r")(
        np.clip((cam / vmax + 1.0) * 0.5, 0.0, 1.0)
    )[..., :3].astype(np.float32)

    alpha = np.clip(np.abs(cam) / vmax, 0.0, 1.0) * float(alpha_scale)
    out = (1.0 - alpha[..., None]) * base_rgb + alpha[..., None] * color
    return np.clip(out, 0.0, 1.0)


def style_labeled_square_axis(ax, ticks, time_labels, freq_labels):
    ax.set_xticks(ticks, time_labels)
    ax.set_yticks(ticks, freq_labels)
    ax.set_xlabel("Time from FIL start (s)")
    ax.set_ylabel("Frequency (MHz)")
    ax.set_box_aspect(1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_anchor("C")


def save_window_plot(image, cam, start_s, end_s, prob, pred, index, output_dir, freq_top, freq_bottom):
    """Save input / CAM / overlay panels."""

    input_arr = image.squeeze(0).detach().cpu().numpy().astype(np.float32)
    cam_arr = np.asarray(cam, dtype=np.float32)
    overlap_arr = make_overlay(input_arr, cam_arr)

    ticks = np.linspace(0, 511, 6)
    time_labels = ["{:.1f}".format(t) for t in np.linspace(start_s, end_s, 6)]
    freq_labels = ["{:.0f}".format(f) for f in np.linspace(freq_top, freq_bottom, 6)]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13.5, 4.8),
        dpi=125,
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0]},
        constrained_layout=True,
    )

    axes[0].imshow(
        input_arr,
        cmap="viridis",
        interpolation="nearest",
        aspect="equal",
        origin="upper",
        vmin=0.0,
        vmax=1.0,
    )
    axes[0].set_title("Input dynamic spectrum", fontsize=10)
    style_labeled_square_axis(axes[0], ticks, time_labels, freq_labels)

    axes[1].imshow(
        cam_arr,
        cmap="RdBu_r",
        interpolation="nearest",
        aspect="equal",
        origin="upper",
        vmin=-1.0,
        vmax=1.0,
    )
    axes[1].set_title(
        "Predicted Grad-CAM | p(FRB)={:.6f}".format(prob[1]),
        fontsize=10,
    )
    style_labeled_square_axis(axes[1], ticks, time_labels, freq_labels)

    axes[2].imshow(
        overlap_arr,
        interpolation="nearest",
        aspect="equal",
        origin="upper",
    )
    axes[2].set_title("Predicted Grad-CAM overlay", fontsize=10)
    style_labeled_square_axis(axes[2], ticks, time_labels, freq_labels)

    fig.savefig(
        output_dir / "window_{:03d}_{:.3f}-{:.3f}s.png".format(index, start_s, end_s),
        dpi=125,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def save_full_sweep_plot(image, duration_s, output_dir, freq_top, freq_bottom):
    """Save the complete observation."""

    height_inches = 8
    fig, ax = plt.subplots(
        figsize=(height_inches * duration_s, height_inches),
        dpi=125,
    )
    data = image.squeeze(0).detach().cpu().numpy()
    ax.imshow(
        data,
        aspect="equal",
        cmap="viridis",
        origin="upper",
        vmin=0.0,
        vmax=1.0,
    )
    ax.set_box_aspect(1.0 / duration_s)

    second_ticks = np.arange(0, int(np.floor(duration_s)) + 1)
    x_positions = second_ticks / duration_s * (data.shape[1] - 1)
    ax.set_xticks(x_positions, ["{:g}".format(t) for t in second_ticks])

    y_positions = np.linspace(0, 511, 6)
    ax.set_yticks(
        y_positions,
        [
            "{:.0f}".format(f)
            for f in np.linspace(freq_top, freq_bottom, 6)
        ],
    )
    ax.set_xlabel("Time (s)", fontsize=20)
    ax.set_ylabel("Frequency (MHz)", fontsize=20)
    ax.tick_params(axis="both", labelsize=16)
    ax.set_title("Full FIL observation", fontsize=22)
    fig.tight_layout()
    fig.savefig(output_dir / "full_observation_sweep.png")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run model on overlapping windows from a SIGPROC FIL. The final "
            "window is aligned to EOF, and a short non-empty FIL is inferred "
            "as one shorter window."
        )
    )
    parser.add_argument("fil_file")
    parser.add_argument("--checkpoint", default="./results/wtnet_result/wtnet_frb_best.pth")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--window-seconds", type=float, default=DEFAULT_WINDOW_S)
    parser.add_argument("--step-seconds", type=float, default=DEFAULT_STEP_S)
    parser.add_argument("--start-freq-mhz", type=float, default=DEFAULT_START_FREQ_MHZ)
    parser.add_argument("--end-freq-mhz", type=float, default=DEFAULT_END_FREQ_MHZ)
    parser.add_argument(
        "--frequency-trim-multiple",
        type=int,
        default=DEFAULT_FREQ_TRIM_MULTIPLE,
        help=(
            "symmetrically trim selected edge channels to this multiple "
            "(default: 20, matching the FITS selection)"
        ),
    )
    parser.add_argument("--baseband-std", type=float, default=DEFAULT_BASEBAND_STD)
    parser.add_argument("--scaling", type=float, default=DEFAULT_SCALING)
    parser.add_argument(
        "--bit-order",
        choices=("big", "little"),
        default="big",
        help="bit order for packed 1-bit FIL data (default: big)",
    )
    parser.add_argument(
        "--output-dir",
        help=(
            "directory for predictions.csv and CAM plots "
            "(default: <FIL stem>_sliding_infer_CAM)"
        ),
    )
    parser.add_argument("--plot-dir", help=argparse.SUPPRESS)
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="print predictions without saving window PNG files",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.window_seconds <= 0 or args.step_seconds <= 0:
        raise ValueError("window-seconds and step-seconds must be positive")
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    fil_path = Path(args.fil_file)
    if not fil_path.is_file():
        raise FileNotFoundError("FIL file does not exist: {}".format(fil_path))

    header, fil_data, all_frequencies = open_filterbank(fil_path, bitorder=args.bit_order)

    try:
        tsamp = float(header["tsamp"])
        if not np.isfinite(tsamp) or tsamp <= 0:
            raise ValueError("FIL tsamp must be a positive finite value")
        total_samples = int(fil_data.shape[0])
        nifs = int(fil_data.shape[1])
        channel_indices, selected_freqs = choose_frequency_channels(
            all_frequencies,
            args.start_freq_mhz,
            args.end_freq_mhz,
            args.frequency_trim_multiple,
        )

        window_samples = int(round(args.window_seconds / tsamp))
        step_samples = int(round(args.step_seconds / tsamp))
        if window_samples < 1:
            raise ValueError(
                "window-seconds is shorter than half of one FIL time sample"
            )
        if step_samples < 1:
            raise ValueError(
                "step-seconds is shorter than half of one FIL time sample"
            )
        starts = compute_window_starts(
            total_samples, window_samples, step_samples
        )
        window_count = len(starts)
        actual_window_s = window_samples * tsamp
        actual_step_s = step_samples * tsamp
        duration_s = total_samples * tsamp

        model_freqs = selected_freqs[::-1]
        freq_downsample = max(1, len(model_freqs) // 512)
        usable = (len(model_freqs) // freq_downsample) * freq_downsample
        model_freqs = (
            model_freqs[:usable]
            .reshape(-1, freq_downsample)
            .mean(axis=1)
        )
        freq_top = float(model_freqs[0])
        freq_bottom = float(model_freqs[-1])
        plot_freq_top = max(float(args.start_freq_mhz), float(args.end_freq_mhz))
        plot_freq_bottom = min(float(args.start_freq_mhz), float(args.end_freq_mhz))

        print(
            "FIL: samples={}, duration={:.9f} s, tsamp={:.12g} s, "
            "nifs={}, nchans={}".format(
                total_samples,
                duration_s,
                tsamp,
                nifs,
                fil_data.shape[2],
            )
        )
        print(
            "Sliding windows: count={}, requested window/step={:.9g}/{:.9g} s, "
            "sample-aligned window/step={:.9g}/{:.9g} s".format(
                window_count,
                args.window_seconds,
                args.step_seconds,
                actual_window_s,
                actual_step_s,
            )
        )
        print(
            "Actual selected/model frequency direction: top={:.3f} MHz, "
            "bottom={:.3f} MHz".format(freq_top, freq_bottom)
        )
        print(
            "Frequency: top={:.3f} MHz, "
            "bottom={:.3f} MHz".format(plot_freq_top, plot_freq_bottom)
        )
        output_dir_arg = args.output_dir or args.plot_dir
        output_dir = Path(
            output_dir_arg
            or "{}_sliding_infer_CAM".format(fil_path.stem)
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_dir = output_dir / "cam_plots"
        if not args.no_plots:
            plot_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "predictions.csv"

        print("start_s,end_s,p_false,p_true,prediction")
        if window_count == 0:
            print("No inference windows: FIL contains no time samples.")

            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    ["window_index", "start_sample", "sample_count", "start_s",
                     "end_s", "p_false", "p_true", "prediction"]
                )
            print("Saved predictions to: {}".format(csv_path.resolve()))
            return

        if not args.no_plots:
            full_sweep = build_full_sweep(
                fil_data,
                total_samples,
                tsamp,
                channel_indices,
                baseband_std=args.baseband_std,
                scaling=args.scaling,
            )
            save_full_sweep_plot(
                full_sweep,
                duration_s,
                output_dir,
                plot_freq_top,
                plot_freq_bottom,
            )
            print("Saved full observation plot to: {}".format((output_dir / "full_observation_sweep.png").resolve())
            )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model(args.checkpoint, device)

        batch_tensors = []
        batch_meta = []
        csv_handle = csv_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_handle)
        csv_writer.writerow(
            ["window_index", "start_sample", "sample_count", "start_s",
             "end_s", "p_false", "p_true", "prediction"]
        )

        def infer_current_batch():
            if not batch_tensors:
                return
            batch = torch.stack(batch_tensors).to(device)
            with torch.inference_mode():
                if args.no_plots:
                    probabilities = F.softmax(model(batch), dim=1).cpu().numpy()
                    cams = [None] * len(probabilities)
                else:
                    probabilities, cams = predict_with_cam(model, batch, args.threshold)

            for image, (index, start_sample, sample_count), prob, cam in zip(
                batch_tensors, batch_meta, probabilities, cams
            ):
                start_s = start_sample * tsamp
                end_s = (start_sample + sample_count) * tsamp
                pred = "FRB" if prob[1] >= args.threshold else "non-FRB"
                print(
                    "{:.6f},{:.6f},{:.6f},{:.6f},{}".format(
                        start_s, end_s, prob[0], prob[1], pred
                    )
                )
                csv_writer.writerow(
                    [
                        index,
                        start_sample,
                        sample_count,
                        "{:.9f}".format(start_s),
                        "{:.9f}".format(end_s),
                        "{:.9f}".format(float(prob[0])),
                        "{:.9f}".format(float(prob[1])),
                        pred,
                    ]
                )
                if not args.no_plots:
                    save_window_plot(
                        image,
                        cam,
                        start_s,
                        end_s,
                        prob,
                        pred,
                        index,
                        plot_dir,
                        plot_freq_top,
                        plot_freq_bottom,
                    )
            batch_tensors.clear()
            batch_meta.clear()

        try:
            for index, start_sample in enumerate(starts):
                sample_count = min(window_samples, total_samples - start_sample)
                raw = read_window(
                    fil_data,
                    start_sample,
                    sample_count,
                    channel_indices,
                )
                image = preprocess_window(
                    raw,
                    baseband_std=args.baseband_std,
                    scaling=args.scaling,
                )
                tensor = test_transform(torch.from_numpy(image).unsqueeze(0))
                batch_tensors.append(tensor)
                batch_meta.append((index, start_sample, sample_count))
                if len(batch_tensors) == args.batch_size:
                    infer_current_batch()
            infer_current_batch()
        finally:
            csv_handle.close()

        print("Saved predictions to: {}".format(csv_path.resolve()))
        if not args.no_plots:
            print("Saved {} window plots to: {}".format(window_count, plot_dir.resolve())
            )
    finally:
        if isinstance(fil_data, PackedBitFilterbank):
            fil_data.close()
        else:
            mmap = getattr(fil_data, "_mmap", None)
            if mmap is not None:
                mmap.close()


if __name__ == "__main__":
    main()
