import numpy as np
from bbhx.waveformbuild import BBHWaveformFD
from lisatools.sensitivity import AET1SensitivityMatrix
from lisatools.utils.constants import YRSID_SI, PC_SI
import noise_generation

import matplotlib.pyplot as plt
from scipy.signal.windows import hann
from scipy.signal import welch


class Simulator:
    def __init__(self, N, dt, prior, noise_flag=True, sens_kwargs=None, modes=None, seed=None, signal_flag=True, Tobs=None):
        self.noise_flag = noise_flag
        self.signal_flag = signal_flag
        self.N = N
        self.dt = dt
        # self.Tobs = YRSID_SI / 2.
        # self.N_samples = int(self.Tobs / self.dt)
        self.Tobs = float(Tobs) if Tobs is not None else (YRSID_SI / 2.0)
        self.N_samples = int(self.Tobs / self.dt)
        self.Tobs = self.N_samples * self.dt
        
        self.freq = np.fft.rfftfreq(self.N_samples, self.dt)
        self.freq[0] = self.freq[1]
        self.prior = prior
        self.seed = seed
        
        if sens_kwargs is None:
            sens_kwargs = dict(stochastic_params=(self.Tobs,))
        self.sens_mat = AET1SensitivityMatrix(self.freq, **sens_kwargs)
        if modes is None:
            self.modes = [(2,2)]
        else:
            self.modes = modes
        self.wave_gen = BBHWaveformFD(amp_phase_kwargs=dict(run_phenomd=False), use_gpu=False)

    def sample_params(self, prior_dict, seed=None):
        rng = np.random.default_rng(seed)
        param_vector = {key: dist(rng) for key, dist in prior_dict.items()}
        return param_vector

    def sample_data(self, param_vector, seed=None):
        #e.g.: assumes param_vector keys and BBHWaveformFD argument order match
        m1 = param_vector['m1']
        m2 = param_vector['m2']
        chi1z = param_vector['chi1z']
        chi2z = param_vector['chi2z']
        dist = param_vector['dist']
        phi_ref = param_vector['phi_ref']
        f_ref = param_vector['f_ref']
        inc = param_vector['inc']
        lam = param_vector['lam']
        beta = param_vector['beta']
        psi = param_vector['psi']
        t_ref = param_vector['t_ref']
        
        wave_freq_domain = self.wave_gen(
            m1, m2, chi1z, chi2z, dist, phi_ref, f_ref,
            inc, lam, beta, psi, t_ref,
            freqs=self.freq, modes=self.modes,
            direct=False, fill=True, squeeze=True, length=1024
        )[0]

        if not self.signal_flag:
            wave_freq_domain[...] = 0.0 
        
        wave_time_domain = np.fft.irfft(wave_freq_domain, axis=-1)
        
        if self.noise_flag:
            noises = noise_generation.generate_noise(self.N_samples, self.dt, self.sens_mat, seed=seed)
            data_vector_t = wave_time_domain + noises     
        else:
            data_vector_t = wave_time_domain
        
        
        data_vector_f = np.fft.rfft(data_vector_t, axis=-1)
        
        return data_vector_t, data_vector_f

    def simulate(self, N=None):
        if N is None:
            N = self.N
        outputs = []
        base_rng = np.random.default_rng(self.seed)
        for _ in range(N):
            param_seed = base_rng.integers(0, 2**32 - 1)
            noise_seed = base_rng.integers(0, 2**32 - 1)
            param_vector = self.sample_params(self.prior, seed=param_seed)
            data_vector_t, data_vector_f = self.sample_data(param_vector, seed=noise_seed)
            outputs.append({
                'params': param_vector,
                'data_t': data_vector_t,
                'data_f': data_vector_f
            })
        return outputs
