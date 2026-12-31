"""
Multi-speaker SRP-PHAT front-end for a 4-capsule rigid-sphere array (STARSS23 MIC format).

Pipeline per 100 ms block (5 causal STFT frames of 40 ms with 20 ms hop @ 24 kHz):
1. frame_signal / frames_to_fft : windowed framing + rFFT
2. cross_spectrum_phat          : block-averaged cross-spectral matrix R_ij(f) -> PHAT R_tilde_ij(f)
3. gcc_phat                     : fixed Nyquist halving + safe boundary parabolic interpolation
4. build_direction_grid         : level-4 icosahedral geodesic grid (2,562 dirs) + neighbor graph
5. rigid_sphere_steering        : exact 30-term rigid-sphere scattering series
6. srp_map_freq                 : vectorized rigid-sphere SRP-PHAT map per 100 ms block
7. extract_candidates           : graph local maxima + 15-deg spherical NMS + tangent-plane paraboloid fit
"""
import numpy as np
from scipy.signal import get_window
from scipy.special import eval_legendre, spherical_jn, spherical_yn

C_SOUND = 343.0
RADIUS = 0.042
# STARSS23 / Eigenmike em32 capsules (6, 10, 22, 26): (azimuth_deg, elevation_deg)
MIC_DEG = np.array([[45.0, 35.0], [-45.0, -35.0], [135.0, -35.0], [-135.0, 35.0]], float)
PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]


# =============================================================== Geometry
def sph2cart(az_deg, el_deg):
    """Convert (azimuth, elevation) in degrees to unit Cartesian vectors (..., 3)."""
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    cos_el = np.cos(el)
    return np.stack([cos_el * np.cos(az), cos_el * np.sin(az), np.sin(el)], axis=-1)


def cart2sph(v):
    """Convert unit Cartesian vectors (..., 3) to (azimuth_deg, elevation_deg)."""
    v = np.asarray(v, dtype=float)
    return np.rad2deg(np.arctan2(v[..., 1], v[..., 0])), np.rad2deg(np.arcsin(np.clip(v[..., 2], -1.0, 1.0)))


def mic_positions(radius=RADIUS, mic_deg=MIC_DEG):
    """Return (M, 3) capsule coordinates on the sphere surface."""
    return radius * sph2cart(mic_deg[:, 0], mic_deg[:, 1])


# =============================================================== 1 & 2. Framing & STFT
def frame_signal(x, frame_len=960, hop=480, window="hann"):
    """
    Slice multi-channel audio (M, N) into windowed frames (M, T, frame_len).
    At 24 kHz: 960 samples = 40 ms frame, 480 samples = 20 ms hop.
    """
    x = np.atleast_2d(x)
    if x.shape[-1] < frame_len:
        raise ValueError("Signal shorter than one frame.")
    frames = np.lib.stride_tricks.sliding_window_view(x, frame_len, axis=-1)[:, ::hop]
    w = get_window(window, frame_len, fftbins=True) if window else np.ones(frame_len)
    return frames * w


def frames_to_fft(frames, n_fft=1024):
    """Compute rFFT along the frame axis: (M, T, L) -> (M, T, n_fft//2 + 1)."""
    return np.fft.rfft(frames, n=n_fft, axis=-1)


# =============================================================== 3. Cross-Spectrum & Fixed GCC-PHAT
def cross_spectrum_phat(X, pairs=PAIRS, frames_per_block=5, eps=1e-12):
    """
    Compute block-averaged, PHAT-whitened cross-spectra per 100 ms label frame:
        R_ij(b, f)       = (1 / T_b) * sum_{t in block b} X_i(t, f) * conj(X_j(t, f))
        R_tilde_ij(b, f) = R_ij(b, f) / (|R_ij(b, f)| + eps)

    Averaging R_ij BEFORE PHAT normalization suppresses silent/noisy 20 ms frames.
    X: (M, T, F) -> returns R_tilde: (P, B, F) where B = T // frames_per_block.
    """
    _, T, F = X.shape
    B = T // frames_per_block
    if B == 0:
        raise ValueError(f"Need at least {frames_per_block} STFT frames per block, got {T}.")

    # Trim trailing incomplete block and reshape to (M, B, frames_per_block, F)
    Xb = X[:, : B * frames_per_block, :].reshape(X.shape[0], B, frames_per_block, F)
    R = np.stack([(Xb[i] * np.conj(Xb[j])).mean(axis=1) for i, j in pairs], axis=0)  # (P, B, F)
    return R / (np.abs(R) + eps)


def gcc_phat(X, pairs=PAIRS, fs=24000, n_fft=1024, upsample=8, max_lag_samples=6, eps=1e-12):
    """
    Frame-wise GCC-PHAT (useful for CNN input features & diagnostics).
    Fixes:
      1. Halves the Nyquist bin prior to zero-padded irfft to prevent double-counting.
      2. Guards parabolic peak refinement at array boundaries and non-concave points.
    Note: `delay` is a single-source diagnostic only; multi-speaker SRP uses the full spectrum/curve.
    """
    G = np.stack([X[i] * np.conj(X[j]) for i, j in pairs], axis=0)  # (P, T, F)
    G = G / (np.abs(G) + eps)

    # Fix 1: Halve the Nyquist bin (index n_fft//2) when zero-padding an even-length rFFT
    G_pad = G.copy()
    if upsample > 1 and (n_fft % 2 == 0):
        G_pad[..., -1] *= 0.5

    N = n_fft * upsample
    cc_full = np.fft.irfft(G_pad, n=N, axis=-1) * upsample
    L = max_lag_samples * upsample
    cc = np.concatenate([cc_full[..., -L:], cc_full[..., : L + 1]], axis=-1)
    lags = np.arange(-L, L + 1) / upsample

    # Fix 2: Safe parabolic interpolation only on strict interior, concave peaks
    W = cc.shape[-1]
    k = cc.argmax(axis=-1)
    interior = (k > 0) & (k < W - 1)
    km = np.clip(k, 1, W - 2)

    y0 = np.take_along_axis(cc, (km - 1)[..., None], axis=-1)[..., 0]
    y1 = np.take_along_axis(cc, km[..., None], axis=-1)[..., 0]
    y2 = np.take_along_axis(cc, (km + 1)[..., None], axis=-1)[..., 0]
    den = y0 - 2.0 * y1 + y2  # Must be < 0 for a strict local maximum

    valid = interior & (den < -1e-12)
    frac = np.where(valid, np.clip(0.5 * (y0 - y2) / np.where(valid, den, -1.0), -0.5, 0.5), 0.0)
    delay = (lags[k] + frac / upsample) / fs
    return dict(G=G, cc=cc, lags=lags, delay=delay)


# =============================================================== 4. Geodesic Direction Grid
def build_direction_grid(level=4):
    """
    Build an icosahedral geodesic grid on S^2 (level 4 -> 2,562 directions, ~4 deg spacing).
    Returns dirs (D, 3), az/el (deg), faces, and neighbor table nbr (D, 6) padded with D.
    """
    t = (1.0 + 5.0 ** 0.5) / 2.0
    v = np.array([
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ], dtype=float)
    verts = [tuple(p / np.linalg.norm(p)) for p in v]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    for _ in range(level):
        cache, new_faces = {}, []

        def midpoint(a, b):
            key = (a, b) if a < b else (b, a)
            if key not in cache:
                m = np.add(verts[a], verts[b])
                verts.append(tuple(m / np.linalg.norm(m)))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces

    dirs, faces = np.array(verts, dtype=float), np.array(faces, dtype=np.int64)
    D = len(dirs)
    nb = [set() for _ in range(D)]
    for a, b, c in faces:
        nb[a].update((b, c))
        nb[b].update((a, c))
        nb[c].update((a, b))

    # 12 original icosahedron vertices have 5 neighbors; all others have 6. Pad 6th slot with D.
    nbr = np.full((D, 6), D, dtype=np.int64)
    for i, s in enumerate(nb):
        nbr[i, : len(s)] = sorted(s)
    az, el = cart2sph(dirs)
    return dict(dirs=dirs, az=az, el=el, faces=faces, nbr=nbr)


# =============================================================== 5. Rigid-Sphere Steering & SRP Map
def rigid_sphere_steering(freqs, dirs, mic_pos, radius=RADIUS, c=C_SOUND, n_terms=30):
    """
    30-term plane-wave scattering steering vectors on a rigid sphere surface:
        p_phys(f, d) = sum_{n=0}^{n_terms} (2n+1) j^(n+1) / (x^2 h_n^(1)'(x)) * P_n(-d . m_hat)
        a(f, d)      = conj(p_phys(f, d))   [matches rFFT e^(-j 2 pi f t) sign convention]
    Returns: A of shape (F, D, M) complex128.
    """
    freqs = np.asarray(freqs, dtype=float)
    x = 2.0 * np.pi * freqs * radius / c
    dc_mask = x < 1e-9
    x_safe = np.where(dc_mask, 1.0, x)  # dummy nonzero value for DC bins

    n = np.arange(n_terms + 1)[:, None]
    with np.errstate(all="ignore"):
        hp = spherical_jn(n, x_safe[None], derivative=True) + 1j * spherical_yn(n, x_safe[None], derivative=True)
        coef = np.nan_to_num((2 * n + 1) * (1j) ** (n + 1) / (x_safe[None] ** 2 * hp))

    mhat = mic_pos / np.linalg.norm(mic_pos, axis=1, keepdims=True)
    cos_gamma = -(dirs @ mhat.T)  # (D, M)
    P = eval_legendre(n[:, :, None], cos_gamma[None])  # (N+1, D, M)
    A = np.conj(np.einsum("nf,ndm->fdm", coef, P))

    if np.any(dc_mask):
        A[dc_mask] = 1.0 + 0.0j  # Exact analytical limit as f -> 0
    return A


def build_freq_weights(dirs, mic_pos, freqs, pairs=PAIRS, radius=RADIUS, rigid=True, n_terms=30):
    """
    Precompute real-valued steering weight matrix W of shape (2*P*F, D) so SRP-PHAT
    reduces to a single BLAS matrix multiply: Re[g * q] = g_r * q_r - g_i * q_i.
    """
    if rigid:
        A = rigid_sphere_steering(freqs, dirs, mic_pos, radius=radius, n_terms=n_terms)
    else:
        A = np.exp(2j * np.pi * freqs[:, None, None] * (dirs @ mic_pos.T)[None] / C_SOUND)

    # Unit-magnitude normalization prevents shadowing bias when pairing with PHAT R_tilde
    A = A / np.maximum(np.abs(A), 1e-12)
    C = [np.conj(A[..., i]) * A[..., j] for i, j in pairs]  # list of P arrays, each (F, D)
    Wr = np.concatenate([q.real for q in C], axis=0)
    Wi = np.concatenate([q.imag for q in C], axis=0)
    return np.vstack([Wr, -Wi]).astype(np.float32)  # (2*P*F, D)


def srp_map_freq(R_tilde, W, band_idx):
    """
    Compute rigid-sphere SRP-PHAT spatial maps for all 100 ms blocks in one matmul.
    R_tilde : (P, B, F) PHAT cross-spectra from cross_spectrum_phat()
    W       : (2*P*F_sel, D) precomputed weights from build_freq_weights()
    band_idx: 1D array of selected frequency bin indices
    Returns : S of shape (B, D) float32 SRP-PHAT scores.
    """
    g = R_tilde[:, :, band_idx].transpose(1, 0, 2)  # (B, P, F_sel)
    B = g.shape[0]
    n_terms_sum = g.shape[1] * g.shape[2]
    feat = np.concatenate([g.real.reshape(B, -1), g.imag.reshape(B, -1)], axis=1).astype(np.float32)
    return (feat @ W) / n_terms_sum  # (B, D)


# =============================================================== 6. Multi-Speaker Candidate Extraction
def _refine_peak_paraboloid(peak_idx, s, dirs, nbr, max_step_deg=4.0):
    """
    Refine a grid peak on the 2D tangent plane at d0 using its 5-6 neighbors.
    Fits P(u, v) = c0 + c1*u + c2*v + c3*u^2 + c4*u*v + c5*v^2 via least squares.
    """
    D = len(dirs)
    d0 = dirs[peak_idx]
    valid_nbrs = nbr[peak_idx][nbr[peak_idx] < D]
    pts = np.vstack([d0[None, :], dirs[valid_nbrs]])       # (m+1, 3)
    vals = np.concatenate([[s[peak_idx]], s[valid_nbrs]])  # (m+1,)

    # Orthonormal tangent basis (e1, e2) perpendicular to d0
    helper = np.array([0.0, 0.0, 1.0]) if abs(d0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(helper, d0)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d0, e1)

    u = pts @ e1
    v = pts @ e2
    M = np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])
    coef, *_ = np.linalg.lstsq(M, vals, rcond=None)
    _, c1, c2, c3, c4, c5 = coef

    # Check strict negative-definiteness of Hessian H = [[2*c3, c4], [c4, 2*c5]]
    det_H = 4.0 * c3 * c5 - c4 * c4
    if c3 >= 0.0 or det_H <= 1e-12:
        return d0, float(s[peak_idx])

    # Solve H * [u*, v*]^T = -[c1, c2]^T
    u_star = -(2.0 * c5 * c1 - c4 * c2) / det_H
    v_star = -(-c4 * c1 + 2.0 * c3 * c2) / det_H

    # Guard against wild steps outside the local ~4 deg cell
    step = np.hypot(u_star, v_star)
    max_step = np.sin(np.deg2rad(max_step_deg))
    if step > max_step:
        return d0, float(s[peak_idx])

    d_ref = d0 + u_star * e1 + v_star * e2
    d_ref /= np.linalg.norm(d_ref)
    score_ref = float(coef[0] + c1 * u_star + c2 * v_star + c3 * u_star**2 + c4 * u_star * v_star + c5 * v_star**2)
    return d_ref, score_ref


def extract_candidates(s, grid, K=4, nms_deg=15.0, refine=True):
    """
    Extract up to K multi-speaker candidates from a single 1D SRP map `s` (D,):
      1. Vectorized local-maxima test on the geodesic neighbor graph.
      2. Greedy spherical non-maximum suppression (angular radius `nms_deg`).
      3. Tangent-plane paraboloid sub-grid refinement.

    Returns dict with:
      dirs   (k_found, 3) refined unit vectors
      scores (k_found,)   peak SRP scores
      idx    (k_found,)   original grid indices
    """
    dirs, nbr = grid["dirs"], grid["nbr"]
    # Append -inf at padding index D so 5-neighbor vertices compare cleanly against 6 slots
    s_pad = np.append(s, -np.inf)
    is_peak = s > s_pad[nbr].max(axis=1)
    peak_indices = np.flatnonzero(is_peak)

    # Sort local maxima descending by SRP score
    order = peak_indices[np.argsort(s[peak_indices])[::-1]]

    cos_thresh = np.cos(np.deg2rad(nms_deg))
    kept_idx, kept_dirs, kept_scores = [], [], []

    for idx in order:
        d_cand = dirs[idx]
        # Suppress if within nms_deg of any already-kept stronger peak
        if kept_dirs and np.any(np.dot(kept_dirs, d_cand) > cos_thresh):
            continue

        if refine:
            d_ref, sc_ref = _refine_peak_paraboloid(idx, s, dirs, nbr)
        else:
            d_ref, sc_ref = d_cand, float(s[idx])

        kept_idx.append(int(idx))
        kept_dirs.append(d_ref)
        kept_scores.append(sc_ref)
        if len(kept_idx) == K:
            break

    return dict(
        dirs=np.array(kept_dirs, dtype=float).reshape(-1, 3),
        scores=np.array(kept_scores, dtype=float),
        idx=np.array(kept_idx, dtype=np.int64),
    )


# =============================================================== 7. Rigid-Sphere Multi-Source Demo
def simulate_rigid_sphere(dirs_deg, mic_pos, fs=24000, dur=0.5, snr_db=20.0, radius=RADIUS, seed=0):
    """Simulate multiple uncorrelated wideband sources impinging on a rigid sphere."""
    rng = np.random.default_rng(seed)
    N = int(dur * fs)
    freqs = np.fft.rfftfreq(N, 1.0 / fs)
    src_dirs = np.array([sph2cart(az, el) for az, el in dirs_deg])  # (S, 3)
    # Compute exact rigid-sphere transfer functions (F, S, M)
    A = rigid_sphere_steering(freqs, src_dirs, mic_pos, radius=radius, n_terms=30)

    X = np.zeros((len(mic_pos), len(freqs)), dtype=complex)
    for s_idx in range(len(dirs_deg)):
        S = np.fft.rfft(rng.standard_normal(N))
        X += A[:, s_idx, :].T * S[None, :]  # (M, F)

    x = np.fft.irfft(X, n=N, axis=-1)
    noise = rng.standard_normal(x.shape) * x.std() * 10.0 ** (-snr_db / 20.0)
    return x + noise


if __name__ == "__main__":
    fs, n_fft = 24000, 1024
    mic = mic_positions()
    truths = [(40.0, 20.0), (-110.0, -15.0)]  # Two simultaneous speakers

    x = simulate_rigid_sphere(truths, mic, fs=fs, dur=0.5, snr_db=20.0)
    frames = frame_signal(x[:, 4800 : 4800 + 2880])          # 1 block = 5 STFT frames (100 ms + 20 ms overlap)
    X = frames_to_fft(frames, n_fft=n_fft)
    R_tilde = cross_spectrum_phat(X, frames_per_block=5)     # (6, 1, 513)

    grid = build_direction_grid(level=4)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / fs)
    band = np.where((freqs >= 200.0) & (freqs <= 8000.0))[0]
    W = build_freq_weights(grid["dirs"], mic, freqs[band], rigid=True, n_terms=30)

    S = srp_map_freq(R_tilde, W, band)                       # (1, 2562)
    cands = extract_candidates(S[0], grid, K=4, nms_deg=15.0, refine=True)

    print("True sources (az, el):", truths)
    for rank, (d, sc) in enumerate(zip(cands["dirs"], cands["scores"]), 1):
        az, el = cart2sph(d)
        errs = [np.rad2deg(np.arccos(np.clip(d @ sph2cart(*t), -1.0, 1.0))) for t in truths]
        print(f"Candidate {rank}: az={az:7.2f}°, el={el:6.2f}° | score={sc:.4f} | min err={min(errs):.2f}°")