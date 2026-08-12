import os

import cv2
import numpy as np


def ns_gen(rng=None):
    if rng is None: rng = np.random.default_rng()
    # Stripe noise
    cut = 512
    img_noise = rng.random((cut, 1)).astype(np.float32)
    mask = np.where(rng.random((cut, 1)) < 0.04, 1.0, 0.0).astype(np.float32)

    mask_mask = np.linspace(0.0, 1.0, cut // 3, dtype=np.float32)
    mask[:len(mask_mask), 0] *= mask_mask
    mask[-len(mask_mask):, 0] *= mask_mask[::-1]

    max_freq_width = 8
    min_width = 5
    if max_freq_width < min_width:
        max_freq_width = min_width
    k_size = rng.choice(np.arange(min_width, max_freq_width + 1, 2))
    kernel = np.ones((k_size, k_size), dtype=np.float32) / (k_size * k_size)

    img_noise = cv2.filter2D(img_noise, -1, kernel=kernel)
    mask = cv2.filter2D(mask, -1, kernel=kernel)

    img_noise -= np.mean(img_noise)
    amplitude_range = (2.0, 5.0)
    amplitude_factor = rng.uniform(low=amplitude_range[0], high=amplitude_range[1], size=(cut, 1)).astype(np.float32)
    img_noise *= amplitude_factor

    # Beta distribution
    u = rng.beta(2.5, 2.5, size=cut).astype(np.float32)
    p = (0.25 * cut + 0.5 * cut * u).astype(np.int32)

    # turning point p
    t = np.arange(cut, dtype=np.float32)[None, :]
    pf = p[:, None].astype(np.float32)

    wL = 1.0 - t / np.maximum(pf, 1.0)
    wL = np.clip(wL, 0.0, 1.0)

    wR = -(t - pf) / np.maximum((cut - pf), 1.0)
    wR = np.clip(wR, -1.0, 0.0)

    gamma_t = float(rng.uniform(0.85, 1.15))
    wL = (wL ** gamma_t)
    wR = -(((-wR) ** gamma_t))

    # Combine
    w = wL + wR
    mat = (img_noise * w).astype(np.float32)
    stripe_noise = (mask * mat).astype(np.float32)

    """
    # Add horizontal narrow-band RFI at the stripe location
    if rng.random() < 0.8:
        stripe_rows = np.where(mask[:, 0] > 0.1)[0]
        if len(stripe_rows) > 0:
            segments = find_continuous_segments(stripe_rows)

            q1, q3 = np.quantile(stripe_noise, [0.25, 0.75])
            iqr = max(1e-6, q3 - q1)
            scale_ref = iqr / 1.349

            H, W = stripe_noise.shape

            for seg_start, seg_end in segments:
                if rng.random() < 0.8:
                    add_horizontal_rfi_in_segment(
                        stripe_noise, seg_start, seg_end, scale_ref, rng, H, W, k_size
                    )

            stripe_noise = np.clip(stripe_noise, -10.0, 10.0)
    """
    return stripe_noise


# Group nearby row indices into continuous frequency-band segments
def find_continuous_segments(indices, max_gap=5):
    if len(indices) == 0:
        return []

    segments = []
    start = indices[0]

    for i in range(1, len(indices)):
        if indices[i] - indices[i - 1] > max_gap:
            segments.append((start, indices[i - 1]))
            start = indices[i]

    segments.append((start, indices[-1]))
    return segments


# Add narrowband RFI within a selected stripe segment
def add_horizontal_rfi_in_segment(stripe_noise, y1, y2, scale_ref, rng, H, W, k_size):
    hh = y2 - y1 + 1
    if hh <= 0:
        return

    n_band = rng.integers(1, min(4, max(2, hh // 10)))

    for _ in range(n_band):
        y = rng.integers(y1, y2 + 1)
        # h = rng.integers(max(1, hh // 200), max(2, hh // 40))

        h_min = k_size // 2  # Minimum width: 1/2 of k_size
        h_max = min(hh, int(k_size * 1.5))  # Maximum width: 1.5 times k_size
        if h_min > h_max:
            continue
        h = rng.integers(h_min, h_max + 1)

        y1_band = max(y1, int(np.clip(y, 0, H - 1)))
        y2_band = min(y2 + 1, int(np.clip(y + h, 1, H)))

        hh_band = y2_band - y1_band
        if hh_band <= 0:
            continue

        edge = max(1, min(3, hh_band // 2))
        p_row_base = np.ones(hh_band, dtype=np.float32)
        if edge > 0:
            ramp = np.linspace(0.6, 1.0, edge, dtype=np.float32)
            p_row_base[:edge] = ramp
            p_row_base[-edge:] = ramp[::-1]

        fill_factor = rng.uniform(0.3, 1.0)
        p_row_final = p_row_base * fill_factor

        # Time envelope
        env_t = (1.0 + 0.12 * rng.normal(0.0, 1.0, size=W).astype(np.float32))
        k = np.array([1, 2, 3, 2, 1], dtype=np.float32)
        k /= k.sum()
        env_t = np.convolve(env_t, k, mode="same")
        env_t = np.clip(env_t, 0.85, 1.15).astype(np.float32)

        U = rng.random((hh_band, W)).astype(np.float32)
        mask2d = (U < p_row_final[:, None]).astype(np.float32)
        rfi_shape = env_t[None, :] * mask2d

        current_stripe = stripe_noise[y1_band:y2_band, :]

        # amp = (0.3 + 0.7 * rng.random()) * scale_ref
        amp = (0.5 + 1.5 * rng.random()) * scale_ref
        rfi_signal = amp * rfi_shape
        condition = current_stripe < rfi_signal
        enhanced_region = np.where(condition, rfi_signal, current_stripe)

        stripe_noise[y1_band:y2_band, :] = enhanced_region

def noise_gen(rng=None):
    if rng is None: rng = np.random.default_rng()
    # White noise
    cut = 512
    img_noise = rng.random((cut, cut)).astype(np.float32)
    img_noise[img_noise < rng.random() * 0.5] = 0
    return img_noise


def check_dir(path):
    try:
        os.makedirs(path, exist_ok=True)
    except OSError as e:
        if e.errno != 17:
            print(f"Error creating directory {path}: {e}")
            raise


# Tukey window:
# Middle section: Flat (value 1)
# Edge section: Cosine cone transition to 0
def tukey_flat(n, edge_frac):
    n = int(n)
    if n <= 2 or edge_frac <= 0:
        return np.ones(n, dtype=np.float32)
    L = int(round(edge_frac * n))
    L = max(1, min(L, n // 2))
    win = np.ones(n, dtype=np.float32)
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, L, dtype=np.float32)))
    win[:L] = ramp
    win[-L:] = ramp[::-1]
    return win.astype(np.float32)

# Add RFI
def add_noise(data, scale_ref=None, rng=None):
    out = data.copy().astype(np.float32)
    H, W = out.shape

    if rng is None: rng = np.random.default_rng()

    # weak irregular narrowband stripes with structured temporal variation
    if rng.random() < 1.0:
        # n_band = rng.integers(2, 5)
        coverage_fraction = rng.uniform(0.1, 0.25)
        n_band = int(H * coverage_fraction)

        for _ in range(n_band):
            y = rng.integers(0, H)

            h = rng.uniform(1, 3)

            y1, y2 = int(np.clip(y, 0, H - 1)), int(np.clip(y + h, 1, H))
            hh = y2 - y1
            if hh <= 0:
                continue

            edge = max(1, min(3, hh // 2))
            p_row_base = np.ones(hh, dtype=np.float32)
            if edge > 0:
                ramp = np.linspace(0.6, 1.0, edge, dtype=np.float32)
                p_row_base[:edge] = ramp
                p_row_base[-edge:] = ramp[::-1]
            fill_factor = rng.uniform(0.3, 1.0)
            p_row_final = p_row_base * fill_factor

            env_t = (1.0 + 0.12 * rng.normal(0.0, 1.0, size=W)).astype(np.float32)
            k = np.array([1, 2, 3, 2, 1], dtype=np.float32); k /= k.sum()
            env_t = np.convolve(env_t, k, mode="same")
            env_t = np.clip(env_t, 0.85, 1.15).astype(np.float32)

            U = rng.random((hh, W)).astype(np.float32)
            continuous_mask2d = (U < p_row_final[:, None]).astype(np.float32)
            continuous_rfi_shape = env_t[None, :] * continuous_mask2d

            P_min = max(10, W // 40)
            P_max = max(P_min + 1, W // 10)
            P = int(rng.integers(P_min, P_max))
            duty = rng.uniform(0.3, 0.7)
            w_nom = int(np.clip(int(P * duty), 5, max(10, W // 8)))
            phase = int(rng.integers(0, P))

            burst_mask_1d = np.zeros(W, dtype=np.float32)

            ts = []
            t = phase
            P_now = P
            while t < W:
                if rng.random() >= 0.3:
                    ts.append(t)
                dP = rng.integers(-max(2, P_now // 40), max(2, P_now // 40) + 1)
                P_now = int(np.clip(P_now + dP, P_min, P_max))
                t += P_now

            for t0 in ts:
                jitter = int(max(2, 0.3 * P))
                start = int(np.clip(t0 + rng.integers(-jitter, jitter + 1), 0, W - 1))
                w_jit = rng.integers(-max(1, w_nom // 3), max(2, w_nom // 3) + 1)
                w = int(np.clip(w_nom + w_jit, 2, W - start))
                end = int(min(W, start + w))
                if end <= start:
                    continue

                burst_mask_1d[start:end] = 1.0

            attenuation_factor = rng.uniform(0.1, 0.3)
            combined_weights = attenuation_factor + (1 - attenuation_factor) * burst_mask_1d

            final_rfi_shape = continuous_rfi_shape * combined_weights[None, :]

            if rng.random() < 0.5:
                amp = (0.3 + 0.7 * rng.random()) * scale_ref
                out[y1:y2, :] += amp * final_rfi_shape
            else:
                depth = rng.uniform(0.1, 0.9)
                multiplicative_factor = 1.0 - depth * final_rfi_shape
                out[y1:y2, :] *= multiplicative_factor

    # Narrowband stripe interference:
    # structured RFI patterns extending along the time dimension
    if rng.random() < 1.0:  # 0.5
        n_band = rng.integers(2, 5)
        for _ in range(n_band):

            y = rng.integers(0, H)
            # h = rng.integers(max(1, H // 200), max(2, H // 40))

            max_freq_width = 10
            min_width = 5
            if max_freq_width < min_width:
                max_freq_width = min_width
            h = rng.choice(np.arange(min_width, max_freq_width + 1, 2))

            y1, y2 = int(np.clip(y, 0, H - 1)), int(np.clip(y + h, 1, H))

            hh = y2 - y1
            if hh <= 0:
                continue

            edge = max(1, min(3, hh // 2))
            p_row_base = np.ones(hh, dtype=np.float32)
            if edge > 0:
                ramp = np.linspace(0.6, 1.0, edge, dtype=np.float32)
                p_row_base[:edge] = ramp
                p_row_base[-edge:] = ramp[::-1]

            fill_factor = rng.uniform(0.3, 1.0)

            p_row_final = p_row_base * fill_factor

            env_t = (1.0 + 0.12 * rng.normal(0.0, 1.0, size=W).astype(np.float32))
            k = np.array([1, 2, 3, 2, 1], dtype=np.float32);
            k /= k.sum()
            env_t = np.convolve(env_t, k, mode="same")
            env_t = np.clip(env_t, 0.85, 1.15).astype(np.float32)

            U = rng.random((hh, W)).astype(np.float32)
            mask2d = (U < p_row_final[:, None]).astype(np.float32)

            rfi_shape = env_t[None, :] * mask2d
            if rng.random() < 0.5:
                amp = (0.3 + 0.7 * rng.random()) * scale_ref
                # amp = (0.5 + 1.5 * rng.random()) * scale_ref
                out[y1:y2, :] += amp * rfi_shape
            else:
                if rng.random() < 0.8:
                    depth = rng.uniform(0.1, 0.6)
                else:
                    depth = rng.uniform(0.8, 0.99)
                multiplicative_factor = 1.0 - depth * rfi_shape
                out[y1:y2, :] *= multiplicative_factor

                if True:
                    n_blocks = rng.integers(1, 3)
                    for _ in range(n_blocks):
                        y1_block, y2_block = y1, y2
                        hh_block = hh
                        if hh_block <= 0:
                            continue

                        P_min = max(10, W // 20)
                        P_max = max(P_min + 1, W // 5)
                        P = int(rng.integers(P_min, P_max))
                        jitter = int(max(2, 0.3 * P))
                        duty = rng.uniform(0.1, 0.4)
                        w_nom = int(np.clip(int(P * duty), 2, max(3, W // 32)))
                        phase = int(rng.integers(0, P))

                        amp0 = (0.2 + 0.8 * rng.random()) * scale_ref

                        edge_f = float(rng.uniform(0.25, 0.55))
                        win_f = tukey_flat(max(1, hh_block), edge_f).astype(np.float32)

                        softness_power = float(rng.uniform(0.8, 1.2))
                        win_f = win_f ** softness_power

                        ts = []
                        t = phase
                        P_now = P
                        while t < W:
                            if rng.random() >= 0.3:
                                ts.append(t)
                            dP = rng.integers(-max(2, P_now // 40), max(2, P_now // 40) + 1)
                            P_now = int(np.clip(P_now + dP, P_min, P_max))
                            t += P_now

                        for t0 in ts:
                            start = int(np.clip(t0 + rng.integers(-jitter, jitter + 1), 0, W - 1))

                            w_jit = rng.integers(-max(1, w_nom // 3), max(2, w_nom // 3) + 1)
                            w = int(np.clip(w_nom + w_jit, 2, W - start))
                            end = int(min(W, start + w))
                            if end <= start:
                                continue

                            amp = amp0 * (1.0 + 0.3 * (rng.random() - 0.5))

                            edge_t = float(rng.uniform(0.25, 0.55))
                            win_t = tukey_flat(max(1, end - start), edge_t).astype(np.float32)
                            win_t = win_t ** softness_power

                            mask2d = (np.outer(win_f, win_t)).astype(np.float32)
                            mask2d = mask2d ** softness_power

                            if rng.random() < 0.7:
                                Lw = end - start
                                tilt = float(rng.uniform(-0.12, 0.12))
                                x = np.linspace(-0.5, 0.5, Lw, dtype=np.float32)
                                tilt_w = (1.0 + tilt * x)
                                mask2d = (mask2d * tilt_w[None, :]).astype(np.float32)

                            if rng.random() < 0.8:
                                hh_tex = y2_block - y1_block
                                ww = end - start
                                tex = rng.normal(0.0, 1.0, size=(hh_tex, ww)).astype(np.float32)
                                ktex = np.array([[1, 2, 1],
                                                 [2, 4, 2],
                                                 [1, 2, 1]], dtype=np.float32)
                                ktex /= ktex.sum()
                                tex = cv2.filter2D(tex, -1, ktex)
                                tex = np.clip(tex, -2.5, 2.5) / 6.0
                                mask2d = mask2d * (1.0 + 0.15 * tex)

                            out[y1_block:y2_block, start:end] += amp * mask2d

    # Blocky narrowband interference:
    # localized block-like RFI structures in the time-frequency plane
    if rng.random() < 0.3:# 0.4
        n_bands = rng.integers(1, 5)
        for _ in range(n_bands):
            y = rng.integers(0, H)
            h = rng.integers(max(1, H // 128), max(2, H // 32))
            y1, y2 = int(np.clip(y, 0, H - 1)), int(np.clip(y + h, 1, H))

            P_min = max(5, W // 40)  # ~2.5% W
            P_max = max(P_min + 1, W // 8)  # ~12.5% W
            P = int(rng.integers(P_min, P_max))
            jitter = int(max(1, 0.2 * P))
            duty = rng.uniform(0.05, 0.5)
            w_nom = int(np.clip(int(P * duty), 1, max(2, W // 16)))
            phase = int(rng.integers(0, P))

            amp0 = (0.1 + 0.9 * rng.random()) * scale_ref

            edge_f = float(rng.uniform(0.15, 0.45))
            win_f = tukey_flat(max(1, y2 - y1), edge_f).astype(np.float32)

            softness_power = float(rng.uniform(0.9, 1.15))
            win_f = win_f ** softness_power

            ts = []
            t = phase
            P_now = P
            while t < W:
                if rng.random() >= 0.08:
                    ts.append(t)
                dP = rng.integers(-max(1, P_now // 50), max(1, P_now // 50) + 1)
                P_now = int(np.clip(P_now + dP, P_min, P_max))
                t += P_now

            for t0 in ts:
                start = int(np.clip(t0 + rng.integers(-jitter, jitter + 1), 0, W - 1))

                w_jit = rng.integers(-max(1, w_nom // 4), max(2, w_nom // 4) + 1)
                w = int(np.clip(w_nom + w_jit, 1, W - start))
                end = int(min(W, start + w))
                if end <= start:
                    continue

                amp = amp0 * (1.0 + 0.2 * (rng.random() - 0.5))

                edge_t = float(rng.uniform(0.15, 0.45))
                win_t = tukey_flat(max(1, end - start), edge_t).astype(np.float32)
                win_t = win_t ** softness_power

                mask2d = (np.outer(win_f, win_t)).astype(np.float32)
                mask2d = mask2d ** softness_power

                if rng.random() < 0.6:
                    Lw = end - start
                    tilt = float(rng.uniform(-0.08, 0.08))
                    x = np.linspace(-0.5, 0.5, Lw, dtype=np.float32)
                    tilt_w = (1.0 + tilt * x)
                    mask2d = (mask2d * tilt_w[None, :]).astype(np.float32)

                if rng.random() < 0.7:
                    hh = y2 - y1
                    ww = end - start
                    tex = rng.normal(0.0, 1.0, size=(hh, ww)).astype(np.float32)
                    ktex = np.array([[1, 2, 1],
                                     [2, 4, 2],
                                     [1, 2, 1]], dtype=np.float32)
                    ktex /= ktex.sum()
                    tex = cv2.filter2D(tex, -1, ktex)
                    tex = np.clip(tex, -2.0, 2.0) / 8.0
                    mask2d = mask2d * (1.0 + 0.12 * tex)

                out[y1:y2, start:end] += amp * mask2d

    # Periodic narrowband interference:
    # repeated stripe-like RFI patterns with temporal periodicity
    if rng.random() < 0.7:
        # Generate 1 to 3 periodic interference lines
        n_band = rng.integers(3, 7)

        for _ in range(n_band):
            # 1-3 pixels high
            y = rng.integers(0, H - 3)
            h = rng.integers(1, 4)

            # Period: The pixel distance between two pulses
            P = rng.integers(30, 100)

            # Duty cycle, 0.2: sparser dashed lines, 0.6: denser dashed lines
            duty = rng.uniform(0.2, 0.6)

            phase = rng.integers(0, P)

            t_idx = np.arange(W)
            time_mask = ((t_idx + phase) % P) < (P * duty)
            time_mask = time_mask.astype(np.float32)

            amp = (0.2+ 0.8 * rng.random()) * scale_ref

            out[y:y + h, :] += amp * time_mask[None, :]

    # Narrowband pulse spikes:
    # sparse localized RFI spikes along narrow frequency channels
    if rng.random() < 0.3:# 0.4
        cols = rng.integers(0, W, size=rng.integers(5, 30))
        for c in cols:
            y = rng.integers(0, H)
            h = rng.integers(1, max(2, H // 128))
            y1, y2 = int(np.clip(y, 0, H - 1)), int(np.clip(y + h, 1, H))
            out[y1:y2, c] += (0.5 + 1.0 * rng.random()) * scale_ref

    # Global pulse spikes:
    # sparse impulsive RFI distributed across the dynamic spectrum
    if rng.random() < 0.3:# 0.3
        n = rng.integers(10, 200)
        ys = rng.integers(0, H, size=n)
        xs = rng.integers(0, W, size=n)
        out[ys, xs] += (0.2 + 0.8 * rng.random(n)) * scale_ref

    # Bandpass distortion:
    # broad-band gain or attenuation variation across time and frequency
    if rng.random() < 0.7:
        s = rng.uniform(0, 1)  # 0: Weakest, 1: Strongest

        def smooth_time_env(L, std=0.15, corr_frac=0.05):
            base = rng.normal(0.0, std, size=L).astype(np.float32)
            r = max(1, int(corr_frac * L))
            x = np.arange(-3 * r, 3 * r + 1, dtype=np.float32)
            k = np.exp(-0.5 * (x / (0.35 * r + 1e-6)) ** 2)
            k /= k.sum()
            env = np.convolve(base, k, mode="same")
            env = (env - env.mean()) / (env.std() + 1e-6)
            env = 1.0 + 0.15 * env
            return np.clip(env, 0.90, 1.10)

        # vertical = rng.random() < 0.5
        vertical = True
        if vertical:
            t_cov = rng.uniform(0.3, 1.0)
            t0 = int(rng.integers(0, max(1, W - int(t_cov * W) + 1)))
            t1, t2 = t0, min(W, t0 + int(t_cov * W))

            if rng.random() < 0:
                yc = int(rng.integers(H // 6, H - H // 6))
                bw = int(rng.integers(max(5, H // 16), max(10, H // 5)))
                depth = float(rng.uniform(0.1, 0.60))
                bandstop = (rng.random() < 0.6)

                yidx = np.arange(H, dtype=np.float32)
                shape = np.exp(-0.5 * ((yidx - yc) / (bw / 2.355)) ** 2)
                shape = (shape - shape.min()) / (shape.max() - shape.min() + 1e-6)

                mult_f = 1.0 - depth * shape if bandstop else 1.0 + depth * shape
                env_t = smooth_time_env(t2 - t1, std=0.15, corr_frac=0.05)
                mult = np.clip(mult_f[:, None] * env_t[None, :], 0.5, 1.5).astype(np.float32)
                mult = (1.0 + s * (mult - 1.0)).astype(np.float32)
                mult = np.clip(mult, 0.85, 1.15).astype(np.float32)
                out[:, t1:t2] *= mult
            else:
                env_t = smooth_time_env(t2 - t1, std=0.1, corr_frac=0.08)
                tilt = float(rng.uniform(-0.05, 0.05))
                f_norm = (np.linspace(-0.5, 0.5, H, dtype=np.float32)).reshape(H, 1)
                mult = env_t[None, :] * (1.0 + tilt * f_norm)
                mult = np.clip(mult, 0.7, 1.3).astype(np.float32)
                mult = (1.0 + s * (mult - 1.0)).astype(np.float32)
                mult = np.clip(mult, 0.90, 1.10).astype(np.float32)
                out[:, t1:t2] *= mult
        else:
            y = int(rng.integers(0, H))
            h = int(rng.integers(max(5, H // 16), max(10, H // 5)))
            y1, y2 = y, min(H, y + h)

            depth = float(rng.uniform(0.1, 0.6))
            bandstop = (rng.random() < 0.6)
            L = y2 - y1
            edge = max(1, int(0.2 * L))
            ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, edge, dtype=np.float32)))
            win_f = np.ones(L, dtype=np.float32)
            win_f[:edge] = ramp
            win_f[-edge:] = ramp[::-1]
            win_f = (win_f - win_f.min()) / (win_f.max() - win_f.min() + 1e-6)

            mult_f = 1.0 - depth * win_f if bandstop else 1.0 + depth * win_f
            env_t = smooth_time_env(W, std=0.12, corr_frac=0.06)
            mult = np.clip(mult_f[:, None] * env_t[None, :], 0.3, 1.8).astype(np.float32)
            mult = (1.0 + s * (mult - 1.0)).astype(np.float32)
            mult = np.clip(mult, 0.85, 1.15).astype(np.float32)
            out[y1:y2, :] *= mult

    # Global gain fluctuation:
    # low-amplitude multiplicative variation over the full dynamic spectrum
    if rng.random() < 0.3:# 0.3
        gain = rng.normal(loc=1.0, scale=0.05, size=(H, W)).astype(np.float32)
        gain = np.clip(gain, 0.8, 1.1)
        out = out * gain

    out = np.clip(out, np.min(data), np.max(data))

    return out