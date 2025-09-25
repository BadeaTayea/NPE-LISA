import numpy as np

# from matplotlib import rc
# rc('font', **{
# 'family': 'serif',
# 'serif': ['Computer Modern Roman'],
# 'size' : 16
# })
# rc('text', usetex=True)

import matplotlib.pyplot as plt
from scipy.signal.windows import hann
from scipy.signal import welch
from scipy import signal

def _welch_channels(data_t, dt, window_length_denominator):
    """
    Compute Welch PSD per channel and return (frequencies, ASD).
    scipy.signal.welch returns the freq grid f from 0 to Nyquist frequency (fs/2).
    """
    fs = 1.0 / dt  # Sampling freq
    n = data_t.shape[-1] # i.e. N from (C, N); number of samples
    win_length = max(8, int(n / window_length_denominator)) # For LISA-like data, 8-16 segments
    window = hann(win_length)

    f_list, asd_list = [], []
    for ch in range(data_t.shape[0]):
        # freq grid, one sided power spectral density estimate Sxx(f)
        # Welch-averaged periodogram of the time series
        # ASD as sqrt(pxx), in units of strain/sqrt(Hz)
        f, pxx = welch(
            data_t[ch],
            window=window,
            noverlap=0,
            nfft=None,
            fs=fs,
            return_onesided=True,
            detrend=False,
            scaling='density',
        )
        f_list.append(f)
        asd_list.append(np.sqrt(pxx))
    return f_list, asd_list



def plot_frequency_domain(
    data_t,
    dt,
    sens_mat,
    num_channels=3,
    window_length_denominator=4.5
):
    """
    Plot per-channel ASD from time-domain data (Welch) and overlay LISA noise ASD.

    Parameters
    ----------
    data_t : array-like, shape (C, N)   # channels A,E,(T)
    dt : float                           # sampling interval
    sens_mat : object with attributes `frequency_arr` and `sens_mat` (C, Nf)
    num_channels : int in {2,3}
    window_length_denominator : float
    """
    if data_t is None:
        raise ValueError("Provide `data_t` with shape (C, N).")
    if getattr(data_t, "ndim", 0) != 2:
        raise ValueError(f"`data_t` must have shape (C, N); got {getattr(data_t, 'shape', None)}.")

    f_list, asd_list = _welch_channels(data_t, dt, window_length_denominator)

    plt.figure()
    labels = ['A', 'E', 'T']
    for i in range(num_channels):
        plt.loglog(f_list[i], asd_list[i], label=f"{labels[i]} Data ASD")
        plt.loglog(sens_mat.frequency_arr, np.sqrt(sens_mat.sens_mat[i]), label=f"{labels[i]} Noise Model ASD")

    plt.xlabel('Frequency [Hz]')
    plt.ylabel(r'ASD [strain$/\sqrt{\mathrm{Hz}}$]')
    plt.grid(True, which='both')
    plt.legend(loc='lower left')
    plt.show()


def plot_waveform_frequency(
    data_f,
    freq,
    num_channels=3,
    labels=('A','E','T'),
    sens_mat=None,
    overlay_noise_model=True,
    title=None,
    ax=None,
    show=False,
):
    """
    Plot |h(f)| per channel on log-log axes, optionally overlaying the LISA noise ASD.

    Parameters
    ----------
    data_f : array-like, shape (C, Nf)
        Frequency-domain data for channels (A,E,(T)).
    freq : array-like, shape (Nf,)
        Frequency grid corresponding to data_f.
    num_channels : {2,3}
        2 for (A,E), 3 for (A,E,T).
    labels : tuple[str]
        Labels for channels in data_f (default ('A','E','T')).
    sens_mat : object or None
        If provided, must expose `frequency_arr` and `sens_mat` (shape (C, Nf_noise)).
    overlay_noise_model : bool
        If True, plot sqrt(PSD) from `sens_mat` (requires `sens_mat`).
    title : str or None
    ax : matplotlib.axes.Axes or None
        If None, a new figure/axes are created.
    show : bool
        If True, call plt.show().

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    data_f = np.asarray(data_f)
    freq = np.asarray(freq)
    if data_f.ndim != 2:
        raise ValueError(f"`data_f` must have shape (C, Nf); got {data_f.shape}.")
    if freq.ndim != 1 or freq.size != data_f.shape[1]:
        raise ValueError("`freq` must be 1D with length matching data_f.shape[1].")
    if num_channels not in (2, 3):
        raise ValueError("`num_channels` must be 2 or 3.")
    if data_f.shape[0] < num_channels:
        raise ValueError(f"`data_f` has {data_f.shape[0]} channels but num_channels={num_channels}.")

    created = False
    if ax is None:
        fig, ax = plt.subplots()
        created = True
    else:
        fig = ax.figure

    for i in range(num_channels):
        ax.loglog(freq, np.abs(data_f[i]), label=f"{labels[i]} |h(f)|")

    if overlay_noise_model:
        if sens_mat is None:
            raise ValueError("`sens_mat` is required when overlay_noise_model=True.")
        f_noise = np.asarray(sens_mat.frequency_arr)
        psd = np.asarray(sens_mat.sens_mat)
        if psd.ndim != 2 or psd.shape[0] < num_channels:
            raise ValueError("`sens_mat.sens_mat` must have shape (C, Nf_noise) with C>=num_channels.")
        for i in range(num_channels):
            ax.loglog(f_noise, np.sqrt(psd[i]), label=f"{labels[i]} Noise ASD")

    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel(r"Amplitude / $\sqrt{\mathrm{Hz}}$")
    if title:
        ax.set_title(title)
    ax.grid(True, which='both')
    ax.legend(loc='lower left')

    if show:
        plt.show()
    return fig, ax


def plot_time_series(
    data_t,
    dt=None,
    t=None,
    labels=('A','E','T'),
    channels=None,
    title=None,
    ax=None,
    show=False
):
    """
    Plot time-domain strains per channel.

    Parameters
    ----------
    data_t : array-like, shape (C, N)
        Time-domain data (channels × samples), ordered as (A, E, T).
    dt : float, optional
        Sampling interval [s]. Required if `t` is not provided.
    t : array-like, optional
        Time array of length N. If provided, `dt` is ignored.
    labels : tuple[str]
        Channel labels corresponding to rows of `data_t`.
    channels : iterable[int] or None
        Subset of channels to plot (e.g., (0,1)). If None, plot all up to data_t.shape[0].
    title : str or None
        Plot title.
    ax : matplotlib.axes.Axes or None
        Existing axes to draw on. If None, a new figure/axes are created.
    show : bool
        If True, call plt.show().

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    y = np.asarray(data_t)
    if y.ndim != 2:
        raise ValueError(f"`data_t` must have shape (C, N); got {y.shape}.")
    C, N = y.shape

    if t is None:
        if dt is None:
            raise ValueError("Provide either `dt` or `t`.")
        t = np.arange(N) * float(dt)
    else:
        t = np.asarray(t)
        if t.ndim != 1 or t.size != N:
            raise ValueError("`t` must be 1D and have length equal to data_t.shape[1].")

    if channels is None:
        channels = range(min(C, len(labels)))
    else:
        channels = list(channels)
        if any((ch < 0 or ch >= C) for ch in channels):
            raise ValueError("`channels` contains invalid indices.")

    created = False
    if ax is None:
        fig, ax = plt.subplots()
        created = True
    else:
        fig = ax.figure

    for ch in channels:
        lab = labels[ch] if ch < len(labels) else f"ch{ch}"
        ax.plot(t, y[ch].real, label=f"{lab}")

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Strain")
    if title:
        ax.set_title(title)
    ax.grid(True)
    ax.legend(loc='best')

    if show and created:
        plt.show()
    return fig, ax


def plot_time_series_near_merger_all(
    data_t,
    t_ref,
    dt=None,
    t=None,
    window_before=2*3600.0,   # seconds before t_ref
    window_after=1*3600.0,    # seconds after t_ref
    labels=('A','E','T'),
    channels=None,            # e.g. (0,1) for A,E only; None -> all available
    title="Time Domain Signal Near Merger",
    ax=None,
    show=False
):
    """
    Plot all requested channels in time domain around a reference time t_ref.

    Parameters
    ----------
    data_t : array-like, shape (C, N)
        Time-domain data (channels × samples), ordered (A,E,(T)).
    t_ref : float
        Reference/merger time [s] on the same time axis as `t`/`dt`.
    dt : float, optional
        Sampling interval [s]. Required if `t` is not provided.
    t : array-like, optional
        Time array of length N. If provided, `dt` is ignored.
    window_before : float
        Seconds shown before t_ref.
    window_after : float
        Seconds shown after t_ref.
    labels : tuple[str]
        Channel labels.
    channels : iterable[int] or None
        Subset of channels to plot; None uses all up to data_t.shape[0].
    title : str
        Plot title.
    ax : matplotlib.axes.Axes or None
        Existing axes; if None, a new figure/axes are created.
    show : bool
        If True, call plt.show() when creating a new figure.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    y = np.asarray(data_t)
    if y.ndim != 2:
        raise ValueError(f"`data_t` must have shape (C, N); got {y.shape}.")
    C, N = y.shape

    if t is None:
        if dt is None:
            raise ValueError("Provide either `dt` or `t`.")
        t = np.arange(N) * float(dt)
    else:
        t = np.asarray(t)
        if t.ndim != 1 or t.size != N:
            raise ValueError("`t` must be 1D and length N == data_t.shape[1].")

    if channels is None:
        channels = range(min(C, len(labels)))
    else:
        channels = list(channels)
        if any((ch < 0 or ch >= C) for ch in channels):
            raise ValueError("`channels` contains invalid indices.")

    t_min = t_ref - float(window_before)
    t_max = t_ref + float(window_after)

    created = False
    if ax is None:
        fig, ax = plt.subplots()
        created = True
    else:
        fig = ax.figure

    for ch in channels:
        lab = labels[ch] if ch < len(labels) else f"ch{ch}"
        ax.plot(t, y[ch].real, label=lab)

    ax.axvline(t_ref, color='k', linestyle='--', linewidth=1.0, label='t_ref')
    ax.set_xlim(t_min, t_max)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Strain")
    ax.set_title(title)
    ax.grid(True)
    ax.legend(loc='best')

    if show and created:
        plt.show()
    return fig, ax


# Core STFT helper
def _stft_channel(x, dt=None, t=None, nperseg=15000, noverlap=None, window="hann"):
    """
    Compute STFT of a 1-D signal x with either (dt) or (t) provided.
    Returns (f, tt, Zxx) where:
      f   : frequencies [Hz]
      tt  : times [s]
      Zxx : STFT complex matrix (freq x time)
    """
    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError("x must be 1-D.")
    if t is None and dt is None:
        raise ValueError("Provide either dt or t.")
    if t is not None:
        t = np.asarray(t)
        if t.ndim != 1 or t.size != x.size:
            raise ValueError("t must be 1-D and same length as x.")
        # Estimate uniform sampling rate from t
        fs = 1.0 / np.median(np.diff(t))
    else:
        fs = 1.0 / float(dt)

    if noverlap is None:
        noverlap = nperseg // 4

    f, tt, Zxx = signal.stft(
        x,
        fs=fs,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False,
        detrend=False,
        return_onesided=True,
    )

    # If user gave t, convert STFT center times to absolute seconds aligned with that t
    # (signal.stft returns time indices in seconds already; no extra shift needed)
    return f, tt, Zxx

# Single-channel spectrogram
def plot_spectrogram_channel(
    data_t,
    dt=None,
    t=None,
    channel=0,
    fmin=1e-4,
    fmax=0.1,
    nperseg=15000,
    noverlap=None,
    to_db=True,
    vmin=None,
    vmax=None,
    cmap=None,
    title=None,
    ax=None,
    show=False,
):
    """
    Spectrogram (STFT magnitude) for one channel.

    Parameters
    ----------
    data_t : (C, N) array
    dt : float, optional
    t : (N,) array, optional
    channel : int
    fmin, fmax : float
    nperseg, noverlap : int
    to_db : bool          # plot 20*log10(|Zxx|) if True, else |Zxx|
    vmin, vmax : float    # color scaling; if None, autoscale
    cmap : str or None
    """
    Y = np.asarray(data_t)
    if Y.ndim != 2:
        raise ValueError(f"`data_t` must have shape (C, N); got {Y.shape}.")
    if channel < 0 or channel >= Y.shape[0]:
        raise ValueError("Invalid channel index.")
    x = Y[channel].real  # plot real part (time series)

    f, tt, Zxx = _stft_channel(x, dt=dt, t=t, nperseg=nperseg, noverlap=noverlap)
    # Frequency window
    i_lo = np.searchsorted(f, fmin, side="left")
    i_hi = np.searchsorted(f, fmax, side="right")
    f_win = f[i_lo:i_hi]
    Z = Zxx[i_lo:i_hi]

    # Magnitude scaling
    mag = np.abs(Z)
    if to_db:
        eps = 1e-30
        mag = 20.0 * np.log10(np.maximum(mag, eps))

    created = False
    if ax is None:
        fig, ax = plt.subplots()
        created = True
    else:
        fig = ax.figure

    im = ax.pcolormesh(tt, f_win, mag, shading="gouraud", vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_yscale("log")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [Hz]")
    if title:
        ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Magnitude (dB)" if to_db else "Magnitude")

    if show and created:
        plt.show()
    return fig, ax


# Spectrograms of all/some channels in stacked panels #
def plot_spectrogram_channels(
    data_t,
    dt=None,
    t=None,
    channels=None,       # e.g., (0,1,2). None -> all available
    labels=("A","E","T"),
    fmin=1e-4,
    fmax=0.1,
    nperseg=15000,
    noverlap=None,
    to_db=True,
    vmin=None,
    vmax=None,
    cmap=None,
    suptitle="Spectrograms",
    show=False,
):
    """
    Stacked spectrograms for multiple channels (one subplot per channel).
    """
    Y = np.asarray(data_t)
    if Y.ndim != 2:
        raise ValueError(f"`data_t` must have shape (C, N); got {Y.shape}.")
    C, _ = Y.shape
    if channels is None:
        channels = tuple(range(min(C, len(labels))))
    else:
        channels = tuple(channels)
        if any((ch < 0 or ch >= C) for ch in channels):
            raise ValueError("`channels` contains invalid indices.")

    nrows = len(channels)
    fig, axes = plt.subplots(nrows, 1, sharex=True, figsize=(8, 3.0*nrows))
    if nrows == 1:
        axes = [axes]

    for ax, ch in zip(axes, channels):
        lbl = labels[ch] if ch < len(labels) else f"ch{ch}"
        plot_spectrogram_channel(
            data_t,
            dt=dt,
            t=t,
            channel=ch,
            fmin=fmin,
            fmax=fmax,
            nperseg=nperseg,
            noverlap=noverlap,
            to_db=to_db,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            title=f"Channel {lbl}",
            ax=ax,
            show=False,   # defer to outer
        )

    fig.suptitle(suptitle)
    fig.tight_layout()
    if show:
        plt.show()
    return fig, axes
