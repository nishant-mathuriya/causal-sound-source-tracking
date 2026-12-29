"""
SRP-PHAT building blocks for a 4-capsule rigid-ball array (STARSS23 MIC format), far field.

 1. frame_signal          : split each microphone signal into windowed time frames
 2. frames_to_fft         : FFT of every frame
 3. gcc_phat              : G(f) = X_i conj(X_j) / |X_i conj(X_j)|  and  IDFT(G) per pair,
                            delay estimate per pair, and plot_gcc_phat() to look at the curves
 4. build_direction_grid  : icosahedral geodesic grid (level 4 -> 2562 directions) + neighbour graph
 5. srp_map               : SRP-PHAT over the grid, two evaluators:
                              srp_map_gcc  - sums each pair's GCC-PHAT at the delay the direction predicts
                              srp_map_freq - same sum done in the frequency domain with rigid-ball steering

Conventions
  X(f) = sum x(t) exp(-j 2 pi f t).   d = unit vector from the array TOWARD the source.
  Arrival delay at capsule m:  tau_m = -d . r_m / c.
  For pair (i,j):  G_ij = X_i conj(X_j)  ->  IDFT(G_ij) peaks at lag  tau_ij = tau_i - tau_j = -d . (r_i - r_j) / c
"""
import numpy as np
from scipy.signal import get_window
from scipy.special import eval_legendre, spherical_jn, spherical_yn

C_SOUND = 343.0
RADIUS = 0.042
MIC_DEG = np.array([[45, 35], [-45, -35], [135, -35], [-135, 35]], float)   # (azimuth, elevation) of capsules
PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]                  # the 6 microphone pairs


def sph2cart(az_deg, el_deg):
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
# Recheck this after reading. there is possible optimization here.

def cart2sph(v):
    v = np.asarray(v)
    return np.rad2deg(np.arctan2(v[..., 1], v[..., 0])), np.rad2deg(np.arcsin(np.clip(v[..., 2], -1, 1)))


def mic_positions(radius=RADIUS, mic_deg=MIC_DEG):
    return radius * sph2cart(mic_deg[:, 0], mic_deg[:, 1])                 


# =============================================================== 1. framing
def frame_signal(x, frame_len=960, hop=480, window="hann"):
    """x: (M, N) microphone signals -> frames (M, T, frame_len), each multiplied by the window.
    24 kHz: 960 samples = 40 ms frame, 480 = 20 ms hop. Samples after the last full frame are dropped."""
    x = np.atleast_2d(x)
    if x.shape[-1] < frame_len:
        raise ValueError("signal shorter than one frame")
    fr = np.lib.stride_tricks.sliding_window_view(x, frame_len, axis=-1)[:, ::hop]
    w = get_window(window, frame_len) if window else np.ones(frame_len)
    return fr * w


# =============================================================== 2. FFT
def frames_to_fft(frames, n_fft=1024):
    """(M, T, L) -> (M, T, n_fft//2+1) complex spectra (frames are zero-padded to n_fft)."""
    return np.fft.rfft(frames, n=n_fft, axis=-1)


# =============================================================== 3. GCC-PHAT
def gcc_phat(X, pairs=PAIRS, fs=24000, n_fft=1024, upsample=8, max_lag_samples=6, eps=1e-12):
    """
    X: (M, T, F) spectra.  For each pair (i,j) and frame t:
        G(f) = X_i(f) conj(X_j(f)) / |X_i(f) conj(X_j(f))|        (PHAT: keep phase only)
        cc(lag) = IDFT(G)                                         (zero-padded by `upsample` -> sub-sample lags)
    Returns dict:
        G    (P, T, F)  PHAT cross-spectra
        cc   (P, T, W)  GCC-PHAT for lags -max_lag_samples..+max_lag_samples  (W = 2*max_lag*upsample+1)
        lags (W,)       lag axis in samples (fractional)
        delay (P, T)    estimated delay in seconds (argmax + parabolic refinement); tau_ij = tau_i - tau_j
    max_lag_samples=6 is a little over the physical maximum: 6.9 cm / 343 m/s * 24 kHz = 4.8 samples.
    """
    G = np.stack([X[i] * np.conj(X[j]) for i, j in pairs])
    G = G / (np.abs(G) + eps)
    N = n_fft * upsample
    cc_full = np.fft.irfft(G, n=N, axis=-1) * upsample                      # (P, T, N), lag k at index k mod N
    L = max_lag_samples * upsample
    cc = np.concatenate([cc_full[..., -L:], cc_full[..., :L + 1]], axis=-1)
    lags = np.arange(-L, L + 1) / upsample
    k = cc.argmax(-1)
    km = np.clip(k, 1, cc.shape[-1] - 2)                                    # parabolic interpolation around the peak
    y0, y1, y2 = (np.take_along_axis(cc, (km + o)[..., None], -1)[..., 0] for o in (-1, 0, 1))
    den = y0 - 2 * y1 + y2
    frac = np.where(np.abs(den) > 1e-12, 0.5 * (y0 - y2) / den, 0.0)
    delay = (lags[km] + frac / upsample) / fs
    return dict(G=G, cc=cc, lags=lags, delay=delay)


def plot_gcc_phat(out, frame=None, pairs=PAIRS, fs=24000, true_dir=None, mic_pos=None,
                  c=C_SOUND, path="gcc_phat.png"):
    """Plot IDFT(G(f)) vs lag for all 6 pairs (one frame, or the mean over frames if frame=None).
    A red line marks the delay estimate; a dashed black line the delay predicted by true_dir."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cc, lags = out["cc"], out["lags"]
    curve = cc.mean(1) if frame is None else cc[:, frame]
    est = out["delay"].mean(1) if frame is None else out["delay"][:, frame]
    fig, ax = plt.subplots(2, 3, figsize=(13, 6), sharex=True, sharey=True)
    for p, (i, j) in enumerate(pairs):
        a = ax.flat[p]
        a.plot(lags, curve[p], lw=1.3)
        a.axvline(est[p] * fs, color="r", lw=1, label=f"est {est[p]*1e3:.3f} ms")
        if true_dir is not None:
            tau = -np.dot(true_dir, mic_pos[i] - mic_pos[j]) / c
            a.axvline(tau * fs, color="k", ls="--", lw=1, label=f"true {tau*1e3:.3f} ms")
        a.set_title(f"mic {i+1} - mic {j+1}"); a.legend(fontsize=8); a.grid(alpha=.3)
    for a in ax[1]: a.set_xlabel("lag (samples @ 24 kHz)")
    for a in ax[:, 0]: a.set_ylabel("GCC-PHAT")
    fig.suptitle("IDFT of PHAT-weighted cross-spectrum, per microphone pair")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return path


# =============================================================== 4. direction grid
def build_direction_grid(level=4):
    """Icosahedron, every triangle split into 4 `level` times, corners pushed onto the sphere.
    level 4 -> 2562 directions (~4 deg apart). Returns dict: dirs (D,3), az, el (deg), faces, nbr.
    nbr is a (D,6) neighbour table (graph); the 12 original corners have 5 neighbours and the
    6th slot holds the padding index D."""
    t = (1 + 5 ** 0.5) / 2
    v = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
                  (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    verts = [tuple(p / np.linalg.norm(p)) for p in v]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
             (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
             (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(level):
        cache, new = {}, []
        def mid(a, b):
            key = (a, b) if a < b else (b, a)
            if key not in cache:
                m = np.add(verts[a], verts[b]); verts.append(tuple(m / np.linalg.norm(m)))
                cache[key] = len(verts) - 1
            return cache[key]
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new
    dirs, faces = np.array(verts), np.array(faces)
    D = len(dirs)
    nb = [set() for _ in range(D)]
    for a, b, c in faces:
        nb[a] |= {b, c}; nb[b] |= {a, c}; nb[c] |= {a, b}
    nbr = np.full((D, 6), D, dtype=np.int64)
    for i, s in enumerate(nb):
        nbr[i, :len(s)] = sorted(s)
    az, el = cart2sph(dirs)
    return dict(dirs=dirs, az=az, el=el, faces=faces, nbr=nbr)


# =============================================================== 5. SRP map
def build_gcc_lookup(dirs, mic_pos, pairs=PAIRS, fs=24000, upsample=8, max_lag_samples=6, c=C_SOUND):
    """Precompute, once per grid, where on each pair's GCC-PHAT curve every direction reads:
        tau_ij(d) = -d . (r_i - r_j) / c   (samples = tau*fs)  ->  index i0 and interpolation weight w."""
    dr = np.array([mic_pos[i] - mic_pos[j] for i, j in pairs])                # (P, 3)
    tau = -(dirs @ dr.T) / c * fs                                             # (D, P) samples
    pos = (tau + max_lag_samples) * upsample                                  # float index into cc window
    i0 = np.clip(np.floor(pos).astype(int), 0, 2 * max_lag_samples * upsample - 1)
    w = pos - i0
    return dict(i0=i0, w=w, tau=tau)


def srp_map_gcc(cc, lookup):
    """SRP-PHAT map from time-domain GCC-PHAT.  cc: (P, T, W) from gcc_phat().
        P(d) = (1/P) * sum_pairs  GCC_ij( tau_ij(d) )     (linear interpolation, mean over frames)
    Free-field far-field delays; very cheap: 6 table reads per direction."""
    c = cc.mean(1)                                                            # (P, W)
    p = np.arange(c.shape[0])[None, :]
    i0, w = lookup["i0"], lookup["w"]
    return ((1 - w) * c[p, i0] + w * c[p, i0 + 1]).mean(1)                    # (D,)


def rigid_sphere_steering(freqs, dirs, mic_pos, radius=RADIUS, c=C_SOUND, n_terms=30):
    """Plane wave on a rigid sphere, capsules on the surface -> a_m(f, d), shape (F, D, M)
       p = sum_n (2n+1) j^(n+1) / (x^2 h_n'(x)) P_n(cos gamma),  x = 2 pi f a / c,  gamma = angle(-d, capsule)."""
    x = 2 * np.pi * np.maximum(np.asarray(freqs, float), 1.0) * radius / c
    n = np.arange(n_terms + 1)[:, None]
    with np.errstate(all="ignore"):
        hp = spherical_jn(n, x[None], derivative=True) + 1j * spherical_yn(n, x[None], derivative=True)
        coef = np.nan_to_num((2 * n + 1) * (1j) ** (n + 1) / (x[None] ** 2 * hp))
    mhat = mic_pos / np.linalg.norm(mic_pos, axis=1, keepdims=True)
    P = eval_legendre(n[:, :, None], (-(dirs @ mhat.T))[None])
    return np.conj(np.einsum("nf,ndm->fdm", coef, P))                         # conj: DFT sign convention


def build_freq_weights(dirs, mic_pos, freqs, pairs=PAIRS, radius=RADIUS, rigid=True):
    """Precompute W so that the map is one matrix product (see srp_map_freq). Phase-only steering."""
    if rigid:
        A = rigid_sphere_steering(freqs, dirs, mic_pos, radius)
    else:
        A = np.exp(2j * np.pi * freqs[:, None, None] * (dirs @ mic_pos.T)[None] / C_SOUND)
    A = A / np.maximum(np.abs(A), 1e-12)
    C = [np.conj(A[..., i]) * A[..., j] for i, j in pairs]                    # each (F, D)
    Wr = np.concatenate([q.real for q in C]); Wi = np.concatenate([q.imag for q in C])
    return np.vstack([Wr, -Wi]).astype(np.float32)                            # (2*P*F, D)


def srp_map_freq(G, W, band_idx):
    """SRP-PHAT in the frequency domain:  P(d) = sum_f sum_pairs Re[ G_ij(f) conj(a_i) a_j ].
    G: (P, T, F) PHAT cross-spectra from gcc_phat(); W from build_freq_weights(); band_idx = bins used.
    Uses rigid-ball steering, so it models the ball's diffraction, unlike the time-lag version."""
    g = G[:, :, band_idx].mean(1)                                             # (P, F_sel)
    feat = np.concatenate([g.real.ravel(), g.imag.ravel()]).astype(np.float32)
    return (feat @ W) / g.size


def plot_srp_map(s, grid, true_dirs=None, path="srp_map.png", title="SRP-PHAT map"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sc = ax.scatter(grid["az"], grid["el"], c=s, s=9, cmap="viridis")
    if true_dirs is not None:
        for az, el in true_dirs:
            ax.plot(az, el, "r+", ms=14, mew=2)
    k = int(np.argmax(s))
    ax.plot(grid["az"][k], grid["el"][k], "wo", mfc="none", ms=12)
    ax.set_xlabel("azimuth (deg)"); ax.set_ylabel("elevation (deg)"); ax.set_title(title)
    fig.colorbar(sc, label="SRP-PHAT score"); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return path


# =============================================================== demo / test
def simulate_free_field(dirs_deg, mic_pos, fs=24000, dur=1.0, snr_db=15, seed=0):
    """White-noise sources, exact fractional delays tau_m = -d.r_m/c applied in frequency domain."""
    rng = np.random.default_rng(seed)
    N = int(dur * fs); f = np.fft.rfftfreq(N, 1 / fs)
    X = np.zeros((4, len(f)), complex)
    for az, el in dirs_deg:
        S = np.fft.rfft(rng.standard_normal(N))
        tau = -(mic_positions() @ sph2cart(az, el)) / C_SOUND
        X += S[None] * np.exp(-2j * np.pi * f[None] * tau[:, None])
    x = np.fft.irfft(X, n=N, axis=-1)
    return x + rng.standard_normal(x.shape) * x.std() * 10 ** (-snr_db / 20)


if __name__ == "__main__":
    import time
    fs, n_fft, up = 24000, 1024, 8
    mic = mic_positions()
    truth = (40.0, 20.0)
    x = simulate_free_field([truth], mic, fs=fs)
    block = x[:, 4800:4800 + 2880]                       # 100 ms + 20 ms history -> 5 frames

    frames = frame_signal(block)                         # 1
    X = frames_to_fft(frames, n_fft)                     # 2
    out = gcc_phat(X, fs=fs, n_fft=n_fft, upsample=up)   # 3
    print("frames", frames.shape, " spectra", X.shape, " cc", out["cc"].shape)
    plot_gcc_phat(out, frame=None, true_dir=sph2cart(*truth), mic_pos=mic,
                  path="/mnt/user-data/outputs/gcc_phat.png")

    grid = build_direction_grid(4)                       # 4
    print("grid points:", len(grid["dirs"]), " neighbour counts:", np.bincount((grid["nbr"] < len(grid["dirs"])).sum(1)))

    lk = build_gcc_lookup(grid["dirs"], mic, fs=fs, upsample=up)       # 5
    t0 = time.perf_counter(); s1 = srp_map_gcc(out["cc"], lk); t1 = time.perf_counter() - t0
    freqs = np.fft.rfftfreq(n_fft, 1 / fs); band = np.where((freqs >= 200) & (freqs <= 8000))[0]
    W = build_freq_weights(grid["dirs"], mic, freqs[band])
    t0 = time.perf_counter(); s2 = srp_map_freq(out["G"], W, band); t2 = time.perf_counter() - t0
    for name, s, t in (("gcc lookup", s1, t1), ("freq/rigid", s2, t2)):
        k = int(np.argmax(s)); err = np.rad2deg(np.arccos(np.clip(grid["dirs"][k] @ sph2cart(*truth), -1, 1)))
        print(f"{name:11s} peak az/el = {grid['az'][k]:7.1f}/{grid['el'][k]:6.1f}  error {err:4.1f} deg  map time {t*1e3:.1f} ms")
    plot_srp_map(s1, grid, [truth], "/mnt/user-data/outputs/srp_map_gcc.png", "SRP-PHAT (GCC lookup)")
    plot_srp_map(s2, grid, [truth], "/mnt/user-data/outputs/srp_map_freq.png", "SRP-PHAT (frequency domain, rigid ball)")