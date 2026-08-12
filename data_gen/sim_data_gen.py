# SPDX-License-Identifier: Apache-2.0
#
# This file contains code adapted from the RaSPDAM project:
# https://github.com/zhejianglab/RaSPDAM
# Original source:
# https://github.com/zhejianglab/RaSPDAM/blob/main/utils/training_data_gen.py
#
# RaSPDAM is licensed under the Apache License, Version 2.0.
# This file has been modified for the FRBWaveletNet simulation pipeline.
#
# See the LICENSE file in the repository for the full license text.


import os
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import concurrent.futures
import glob
import time
# from scipy.interpolate import interp1d
from scipy.stats import exponnorm
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_gen.noise_gen import check_dir, noise_gen, ns_gen, add_noise
from data_gen.utils import norm, flat


SAVE_NPY = True
TIME_SPAN_MS = 1000.0
FREQ_MIN_MHZ = 1000.0
FREQ_MAX_MHZ = 1500.0


def save_dynamic_spectrum_png(image, output_path, title=None, dm=None, time_span_ms=TIME_SPAN_MS, freq_min_mhz=FREQ_MIN_MHZ, freq_max_mhz=FREQ_MAX_MHZ):
    fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=150)

    im = ax.imshow(
        image[::-1, :],
        aspect="auto",
        origin="lower",
        extent=[0.0, time_span_ms, freq_min_mhz, freq_max_mhz],
        cmap="viridis",
    )

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Frequency (MHz)")

    if title is not None:
        ax.set_title(title)

    if dm is not None:
        ax.text(
            0.98,
            0.98,
            rf"$\mathrm{{DM}} = {dm:.2f}\ \mathrm{{pc}}\ \mathrm{{cm}}^{{-3}}$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color="white",
            bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=3),
        )

    cbar = fig.colorbar(im, ax=ax)
    # cbar.set_label("Normalized intensity")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def markov(L, p, q=None, rng=None):
    if q is None:
        q = p

    rng = rng or np.random.default_rng()
    rands = rng.random(L)
    change = rands > p
    qchange = rands > q
    func = np.zeros_like(rands)
    func[0] = 1.0 if rng.random() < 0.5 else 0.0

    for i in range(L-1):
        if (func[i] == 1 and change[i]) or (func[i] == 0 and qchange[i]):
            func[i+1] = 1-func[i]
        else:
            func[i+1] = func[i]

    return func

def markov_mask_1d(W, p_stay=None, on_prob=None, sigma_smooth=None, rng=None):
    rng = rng or np.random.default_rng()

    if p_stay is None:
        p_stay = rng.uniform(0.94, 0.98)
    if on_prob is None:
        on_prob = rng.uniform(0.7, 0.85)
    if sigma_smooth is None:
        sigma_smooth = rng.uniform(5.0, 15.0)

    pi = float(np.clip(on_prob, 1e-3, 1 - 1e-3))
    p = float(np.clip(p_stay, 1e-3, 1 - 1e-3))

    q = (-p * pi + 2 * pi - 1) / (pi - 1)
    q = float(np.clip(q, 1e-3, 1 - 1e-3))

    m01 = markov(W, p, q, rng=rng).astype(np.float32)

    m_smoothed = gaussian_filter1d(m01, sigma=sigma_smooth)

    m_max = np.max(m_smoothed)
    if m_max > 1e-6:
        m_smoothed = m_smoothed / m_max

    m_smoothed = np.clip(m_smoothed, 0.0, 1.0)

    return m_smoothed

def gaussian_band_envelope(W, center_frac=None, width_frac=None, rng=None, freq_dep_decay=True):
    """
    W: frequency channels
    center_frac: central position
    width_frac: bandwidth score
    freq_dep_decay: should high-frequency attenuation be added?
    """

    rng = rng or np.random.default_rng()
    center_frac = center_frac or rng.uniform(0.3, 0.7)
    width_frac = width_frac or rng.uniform(0.2, 0.6)
    mu = center_frac * (W - 1)
    sigma = (width_frac * (W - 1)) / 2.355
    xs = np.arange(W, dtype=np.float32)
    env = np.exp(-0.5 * ((xs - mu) / max(1e-6, sigma)) ** 2)

    if freq_dep_decay:
        freq_norm = xs / (W - 1)
        decay = (1 - freq_norm) ** 2
        env *= 0.8 + 0.2 * decay

    env /= np.max(env) + 1e-6

    return env

def frb_band_envelope(W, rng=None, add_jitter=True):
    """
    W: frequency channels
    add_jitter: add small noise
    """
    rng = rng or np.random.default_rng()
    gauss = gaussian_band_envelope(W, rng=rng)
    mk = markov_mask_1d(W, rng=rng)
    # mk = ornstein_uhlenbeck_mask(W, rng=rng)

    envelope = gauss * mk

    if add_jitter:
        jitter = 1.0 + rng.normal(0.0, 0.03, W).astype(np.float32)
        envelope *= np.clip(jitter, 0.95, 1.05)

    envelope /= np.max(envelope) + 1e-6

    return envelope


def frb_gen_inner(count):
    original_image_path = "../dataset/training_data/True/"
    check_dir(original_image_path)

    retry_loop_count = 0
    while True:
        current_seed_offset = retry_loop_count * 10000

        rng = np.random.default_rng(count + 60 + current_seed_offset) # 50

        cut = 512
        num = 4096

        dm = 0
        max_dm_attempts = 100
        dm_attempts = 0
        while (dm < 200 or dm > 1000) and dm_attempts < max_dm_attempts:
            dm = 300 + 150 * rng.standard_normal()
            dm_attempts += 1

        if dm_attempts >= max_dm_attempts:
            print(f"Warning: DM generation failed for count {count}, using fallback value")
            dm = rng.uniform(200, 1000)

        freq = np.linspace(1000, 1500, num)[::-1]
        y = (4.15 * dm * (freq ** -2 - freq.max() ** -2) * 1e3 / (49.152 / 1e6)).astype(np.int64)
        y_norm = ((0.8 * y / 20000 + 0.1) * 511).astype(np.int64)
        # freq_norm = (norm(freq) * 511).astype(np.int64)[::-1]
        # y_norm = np.clip(y_norm, 0, 511)
        # freq_norm = np.clip(freq_norm, 0, 511)

        valid_time_mask = (y_norm >= 0) & (y_norm < cut)

        img_high_res = np.zeros((num, cut), dtype=np.float32)

        # Logarithmic uniform distribution
        sigma_base = 10 ** rng.uniform(np.log10(0.2), np.log10(1.0))  # Inner width

        tau_ref = 10 ** rng.uniform(np.log10(0.005), np.log10(0.3))  # Reference scattering scale
        freq_ref = 1500.0

        # Logarithmic uniform distribution
        A = 10 ** rng.uniform(np.log10(1.0), np.log10(2.0))  # Adjust parameters to enhance the signal

        t = np.arange(cut, dtype=np.float32)

        for i in range(num):
            if not valid_time_mask[i]:
                continue

            peak_t = y_norm[i]
            tau = tau_ref * (freq[i] / freq_ref) ** -4
            K = tau / max(sigma_base, 1e-6)
            # EMG
            emg_profile = exponnorm.pdf(t - peak_t, K=K, loc=0.0, scale=sigma_base)
            emg_profile /= np.max(emg_profile) + 1e-6
            img_high_res[i, :] += A * emg_profile

        bin_size = num // cut
        img = np.zeros((cut, cut), dtype=np.float32)
        for j in range(cut):
            start = j * bin_size
            end = min(start + bin_size, num)
            img[j, :] = np.mean(img_high_res[start:end, :], axis=0)

        rng = np.random.default_rng(count + 2124) # 2024

        # Gaussian bandwidth × Markov mask
        # Frequency Direction Modulation
        freq_env = frb_band_envelope(cut, rng=rng)
        img = img * freq_env[:, np.newaxis]

        def jitter(env, scale=0.05):
            j = (1.0 + rng.normal(0.0, scale, size=env.shape)).astype(np.float32)
            return np.clip(env * j, 0.0, None)

        # Apply envelope along frequency axis
        scale = rng.uniform(0.03, 0.07)
        img = jitter(img, scale)

        img_set = img

        # Frequency smoothing, analog frequency resolution
        sigma_f_pix = rng.uniform(0.5, 1.5)
        if sigma_f_pix > 0.3:
            ksz = int(3 * sigma_f_pix) * 2 + 1
            ker = cv2.getGaussianKernel(ksize=ksz, sigma=sigma_f_pix)
            ker2d = ker @ ker.T
            img_set = cv2.filter2D(img_set, -1, kernel=ker2d)

        img_set = img_set
        # ------------------------------------------

        max_attempts = 10

        valid_noise = False
        attempts = 0
        res = None
        while attempts < max_attempts:
            noise_white = noise_gen(rng=rng)
            noise_stripe = ns_gen(rng=rng)
            img_var = img_set

            w_white = 1.5 # 1.5
            w_stripe = 10
            w_frb = 1.0

            # Combine sparse white-noise background and stripe-like structured noise
            base_lin = w_white * noise_white + w_stripe * noise_stripe
            stats_lin = base_lin + w_frb * img_var

            # Estimate the background scale from the synthesized background
            # This scale is used to control the amplitude of additional RFI perturbations
            q1, q3 = np.quantile(base_lin, [0.25, 0.75])
            iqr = max(1e-6, q3 - q1)
            scale_ref = iqr / 1.349

            # Add empirical RFI
            res_lin = stats_lin.copy()
            res_lin = add_noise(res_lin, scale_ref=scale_ref, rng=rng)

            # Square-law mapping
            res = res_lin ** 2
            stats_res = stats_lin ** 2

            # Remove row-wise mean
            res_centered = res - np.mean(res, axis=1, keepdims=True)
            stats_centered = stats_res - np.mean(stats_res, axis=1, keepdims=True)

            # Use the FRB-background reference to define a stable normalization scale
            ref_max = np.max(stats_centered)
            if ref_max <= 0:
                ref_max = 1.0

            # Apply exponential mapping
            target_data_exp = np.exp(res_centered / ref_max + 1)
            target_stats_exp = np.exp(stats_centered / ref_max + 1)

            mean = np.mean(target_stats_exp)
            std = np.std(target_stats_exp)

            # Normalization
            flat_res = flat(target_data_exp, mean=mean, std=std)

            if np.max(flat_res) - np.min(flat_res) == 0:
                attempts += 1
                print(
                    f"Warning: Constant image detected in frb_gen_inner count={count}, (attempt {attempts}/{max_attempts}), regenerating...")
                continue
            else:
                res = flat_res
                valid_noise = True
                break

        if not valid_noise:
            retry_loop_count += 1
            continue

        generated_files = 0

        save_npy = SAVE_NPY
        base_filename = f"FRB_{count:04d}_DM{dm:.2f}"

        if save_npy:
            try:
                data_to_save = res
                npy_name = os.path.join(original_image_path, f"{base_filename}.npy")
                np.save(npy_name, data_to_save.astype(np.float32))

                generated_files += 1
                return generated_files
            except Exception as e:
                print(f"An error occurred while saving the .npy file: {e}")
        else:
            try:
                png_name = os.path.join(original_image_path, f"{base_filename}.png")
                save_dynamic_spectrum_png(
                    res,
                    png_name,
                    title=" ",
                    dm=dm,
                )

                generated_files += 1
                return generated_files
            except Exception as e:
                print(f"An error occurred while saving the .png file: {e}")


# return generated_files


def negative_gen_inner(count):
    rng = np.random.default_rng(count + 1000)

    cut = 512

    original_image_path = "../dataset/training_data/False/"
    check_dir(original_image_path)

    max_attempts = 10
    attempts = 0
    while attempts < max_attempts:
        noise_white = noise_gen(rng=rng)
        noise_stripe = ns_gen(rng=rng)

        w_white = 1.5
        w_stripe = 10

        # Combine sparse white-noise background and stripe-like structured noise
        base_lin = w_white * noise_white + w_stripe * noise_stripe
        stats_lin = base_lin

        # Estimate the background scale from the synthesized background
        # This scale is used to control the amplitude of additional RFI perturbations
        q1, q3 = np.quantile(base_lin, [0.25, 0.75])
        iqr = max(1e-6, q3 - q1)
        scale_ref = iqr / 1.349

        # Add empirical RFI
        res_lin = stats_lin.copy()
        res_lin = add_noise(res_lin, scale_ref=scale_ref, rng=rng)

        # Square-law mapping
        res = res_lin ** 2
        stats_res = stats_lin ** 2

        # Remove row-wise mean
        res_centered = res - np.mean(res, axis=1, keepdims=True)
        stats_centered = stats_res - np.mean(stats_res, axis=1, keepdims=True)

        # Use the background reference to define a stable normalization scale

        ref_max = np.max(stats_centered)
        if ref_max <= 0:
            ref_max = 1.0

        # Apply exponential mapping
        target_data_exp = np.exp(res_centered / ref_max + 1)
        target_stats_exp = np.exp(stats_centered / ref_max + 1)
        mean = np.mean(target_stats_exp)
        std = np.std(target_stats_exp)

        # Normalization
        flat_res = flat(target_data_exp, mean=mean, std=std)

        if np.max(flat_res) - np.min(flat_res) == 0:
            attempts += 1
            print(
                f"Warning: Constant image detected in negative_gen_inner count={count}, (attempt {attempts}/{max_attempts}), regenerating...")
            continue
        else:
            res = flat_res
            break

    if attempts == max_attempts:
        print(
            f"Error: Failed to generate valid image after {max_attempts} attempts for count={count}. Using fallback.")
        fallback_img = rng.random((cut, cut)) * 0.1
        res = fallback_img


    generated_files = 0

    save_npy = SAVE_NPY
    base_filename = f"NEG_{count:04d}"

    if save_npy:
        try:
            data_to_save = res
            npy_name = os.path.join(original_image_path, f"{base_filename}.npy")
            np.save(npy_name, data_to_save.astype(np.float32))

            generated_files += 1

        except Exception as e:
            print(f"An error occurred while saving the .npy file: {e}")
    else:
        try:
            png_name = os.path.join(original_image_path, f"{base_filename}.png")
            save_dynamic_spectrum_png(
                res,
                png_name,
                title=" ",
                dm=None,
            )

            generated_files += 1

        except Exception as e:
            print(f"An error occurred while saving the .png file: {e}")

    return generated_files


def frb_gen(sample_num, thread_num):
    # expected_files = sample_num * 3
    expected_files = sample_num
    futures = []

    with ThreadPoolExecutor(max_workers=thread_num) as pool:
        with tqdm(total=sample_num, desc="Generating FRB samples", unit="sample") as pbar:
            for count in range(sample_num):
                futures.append(pool.submit(frb_gen_inner, count))

            for j in concurrent.futures.as_completed(futures):
                try:
                    j.result()
                except Exception as e:
                    print(f"Error in thread: {e}")
                pbar.update(1)

    actual_files = len(glob.glob("../dataset/training_data/original_EMG/True/FRB_*.npy"))
    print(f"FRB: Expected {expected_files} files, actually generated {actual_files} files")

    if actual_files < expected_files:
        print(f"Warning: Missing {expected_files - actual_files} FRB files!")


def negative_gen(sample_num, thread_num):
    expected_files = sample_num  #  * 3
    futures = []

    with ThreadPoolExecutor(max_workers=thread_num) as pool:
        sample_count = sample_num

        with tqdm(total=sample_count, desc="Generating negative samples",
                  unit="sample", leave=True) as pbar:
            for count in range(sample_count):
                futures.append(pool.submit(negative_gen_inner, count))

            completed_count = 0
            for j in concurrent.futures.as_completed(futures):
                try:
                    j.result()
                    completed_count += 1
                except Exception as e:
                    print(f"Error in thread: {e}")
                pbar.update(1)


    actual_files = len(glob.glob("../dataset/training_data/original_EMG/False/NEG_*.npy"))
    print(f"Negative: Expected {expected_files} files, actually generated {actual_files} files")

    if actual_files < expected_files:
        print(f"Warning: Missing {expected_files - actual_files} negative files!")


if __name__ == '__main__':
    print("Starting FRB sample generation...")
    frb_gen(10000, 16)

    time.sleep(0.1)

    print("\nStarting negative sample generation...")
    negative_gen(10000, 16)

