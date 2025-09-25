import numpy as np
from lisatools.utils.constants import YRSID_SI, PC_SI

def get_prior():
    return {
        'm1':     lambda rng: rng.uniform(5e5, 1e6),
        'm2':     lambda rng: rng.uniform(1e5, 5e5),
        'chi1z':  lambda rng: rng.uniform(-0.9, 0.9),
        'chi2z':  lambda rng: rng.uniform(-0.9, 0.9),
        'dist':   lambda rng: rng.uniform(50e9*PC_SI, 300e9*PC_SI),
        'phi_ref':lambda rng: rng.uniform(0, 2*np.pi),
        'f_ref':  lambda rng: rng.uniform(0, 0.01),
        'inc':    lambda rng: rng.uniform(0, np.pi),
        'lam':    lambda rng: rng.uniform(0, 2*np.pi),
        'beta':   lambda rng: rng.uniform(-np.pi/2, np.pi/2),
        'psi':    lambda rng: rng.uniform(0, np.pi),
        't_ref':  lambda rng: rng.uniform(0.9*YRSID_SI/2, YRSID_SI/2),
    }
