import numpy as np
import matplotlib.pyplot as plt
from numpy import interp

# Utils

def select_band(freq, fmin=None, fmax=None, thin=1):
    f = np.asarray(freq)
    m = np.ones_like(f, dtype=bool)
    if fmin is not None: m &= (f >= fmin)
    if fmax is not None: m &= (f <= fmax)
    idx = np.nonzero(m)[0][::max(1,int(thin))]
    return idx

def _interp_psd(sens_mat, freq, C=3):
    f_noise = np.asarray(sens_mat.frequency_arr)
    Sn_full = np.asarray(sens_mat.sens_mat)
    SnI = np.empty((C, freq.size), float)
    for i in range(C):
        SnI[i] = interp(freq, f_noise, Sn_full[i])
    return SnI

def _df(freq): 
    f = np.asarray(freq); return float(np.mean(np.diff(f)))

def inner(a, b, SnI, df):
    return 4.0 * df * np.sum((a * np.conj(b)) / SnI)

# Model Wrapper

def make_model_from_simulator(sim, fixed_params: dict, keys_to_fit, amplitude_name=None):
    base = fixed_params.copy()
    fit_keys = list(keys_to_fit)
    if amplitude_name is not None:
        fit_keys = [amplitude_name] + fit_keys
    def model(theta, freqs):
        theta = np.asarray(theta, float)
        idx, A = 0, 1.0
        pars = base.copy()
        if amplitude_name is not None:
            A = float(theta[0]); idx = 1
        for k, v in zip(fit_keys[idx:], theta[idx:]):
            pars[k] = float(v)
        f = np.asarray(freqs); Nf = f.size
        length = int(2*(Nf-1))
        out = sim.wave_gen(
            pars['m1'], pars['m2'], pars['chi1z'], pars['chi2z'], pars['dist'],
            pars['phi_ref'], pars['f_ref'], pars['inc'], pars['lam'], pars['beta'],
            pars['psi'], pars['t_ref'],
            freqs=f, modes=sim.modes,
            direct=False, fill=True, squeeze=True, length=length
        )[0]
        return A * np.asarray(out)
    return model

# Profiling on a band/thinned grid

def profile_1d(
    data_f, freq, sens_mat, sim, fixed_params, *,
    param_key, grid, C=3, profile_amplitude=True,
    fmin=None, fmax=None, thin=1
):
    # select band and thin grid
    idx = select_band(freq, fmin=fmin, fmax=fmax, thin=thin)
    f    = np.asarray(freq)[idx]
    d    = np.asarray(data_f)[:C, :][:, idx]
    SnI  = _interp_psd(sens_mat, f, C=C)
    df   = _df(f)

    d_d = inner(d, d, SnI, df).real
    model0 = make_model_from_simulator(sim, fixed_params.copy(), keys_to_fit=[param_key])

    nll_vals = []
    A_hats   = [] if profile_amplitude else None
    for val in np.asarray(grid, float):
        h0_full = model0([val], f)[:C]        # already on the reduced grid
        if profile_amplitude:
            h0_h0 = inner(h0_full, h0_full, SnI, df).real
            d_h0  = inner(d,       h0_full,  SnI, df).real
            Ahat  = 0.0 if h0_h0 <= 0 else d_h0 / h0_h0
            nll2  = (d_d - d_h0**2 / h0_h0) if h0_h0 > 0 else d_d
            nll   = 0.5 * nll2
            A_hats.append(Ahat)
        else:
            r   = d - h0_full
            nll = 0.5 * inner(r, r, SnI, df).real
        nll_vals.append(nll)
        # free large temporaries explicitly (helps some kernels)
        del h0_full

    nll_vals = np.array(nll_vals, float)
    d2nll    = 2.0 * (nll_vals - np.min(nll_vals))
    i_min    = int(np.argmin(nll_vals))
    return {
        "grid":     np.asarray(grid, float),
        "d2nll":    d2nll,
        "nll_min":  float(nll_vals[i_min]),
        "grid_mle": float(np.asarray(grid)[i_min]),
        "A_hat":    (np.array(A_hats) if profile_amplitude else None),
        "band":     dict(fmin=fmin, fmax=fmax, thin=int(thin), n_freq=len(f)),
    }

def plot_profile_result(res, xlabel, title=None, show=True):
    fig, ax = plt.subplots()
    ax.plot(res["grid"], res["d2nll"], lw=2)
    ax.axhline(1.0, ls='--', c='k', label=r'$2\Delta\mathrm{NLL}=1$')
    ax.set_xlabel(xlabel); ax.set_ylabel(r'$2\Delta\mathrm{NLL}$')
    if title: ax.set_title(title)
    ax.grid(True); ax.legend()
    if show: plt.show()
    return fig, ax





# Visualization of model variation (limit points to plot)
# def visualize_model_variation(sim, fixed_params, param_key, grid, freq,
#                               channel=0, fmin=None, fmax=None, thin=10, max_traces=8, alpha=0.35):
#     idx = select_band(freq, fmin=fmin, fmax=fmax, thin=thin)
#     f   = np.asarray(freq)[idx]
#     base = fixed_params.copy()
#     # pick at most max_traces values spaced across the grid
#     vals = np.linspace(grid[0], grid[-1], min(max_traces, len(grid)))
#     fig, ax = plt.subplots()
#     for val in vals:
#         pars = base.copy(); pars[param_key] = float(val)
#         length = int(2*(len(f)-1))
#         h = sim.wave_gen(
#             pars['m1'], pars['m2'], pars['chi1z'], pars['chi2z'], pars['dist'],
#             pars['phi_ref'], pars['f_ref'], pars['inc'], pars['lam'], pars['beta'],
#             pars['psi'], pars['t_ref'],
#             freqs=f, modes=sim.modes,
#             direct=False, fill=True, squeeze=True, length=length
#         )[0]
#         ax.loglog(f, np.abs(h[channel]), alpha=alpha)
#         del h
#     chan = ('A','E','T')[channel] if channel in (0,1,2) else f'ch{channel}'
#     ax.set_xlabel("Frequency [Hz]"); ax.set_ylabel(r"$|h(f)|$")
#     ax.set_title(f"Model variation vs {param_key} (channel {chan})")
#     ax.grid(True, which='both')
#     plt.show()
#     return fig, ax
