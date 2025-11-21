import numpy as np
from lisatools.utils.constants import YRSID_SI, PC_SI

# def get_prior():
#     return {
#         'm1':     lambda rng: rng.uniform(5e5, 1e6),
#         'm2':     lambda rng: rng.uniform(1e5, 5e5),
#         'chi1z':  lambda rng: rng.uniform(-0.9, 0.9),
#         'chi2z':  lambda rng: rng.uniform(-0.9, 0.9),
#         'dist':   lambda rng: rng.uniform(50e9*PC_SI, 300e9*PC_SI),
#         'phi_ref':lambda rng: rng.uniform(0, 2*np.pi),
#         'f_ref':  lambda rng: rng.uniform(0, 0.01),
#         'inc':    lambda rng: rng.uniform(0, np.pi),
#         'lam':    lambda rng: rng.uniform(0, 2*np.pi),
#         'beta':   lambda rng: rng.uniform(-np.pi/2, np.pi/2),
#         'psi':    lambda rng: rng.uniform(0, np.pi),
#         't_ref':  lambda rng: rng.uniform(0.9*YRSID_SI/2, YRSID_SI/2),
#     }


def get_prior():
    return {
        'm1':     lambda rng: np.exp(rng.uniform(np.log(5e5), np.log(1e6))),   # log-uniform
        'm2':     lambda rng: np.exp(rng.uniform(np.log(1e5), np.log(5e5))),   # log-uniform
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



def get_prior_fixed_extrinsics():
    """
    Prior that varies only:
      - m1, m2, chi1z, chi2z, inc
    All other parameters are fixed to values in FIXED_EXTRINSICS.
    """
    return {
        # parameter of interest (same distribution as before)
        'm1':     lambda rng: np.exp(rng.uniform(np.log(5e5), np.log(1e6))),
        'm2':     lambda rng: np.exp(rng.uniform(np.log(1e5), np.log(5e5))),
        'chi1z':  lambda rng: rng.uniform(-0.9, 0.9),
        'chi2z':  lambda rng: rng.uniform(-0.9, 0.9),
        'inc':    lambda rng: rng.uniform(0, np.pi),

        # all the rest: deterministic priors
        'dist':    lambda rng: FIXED_EXTRINSICS['dist'],
        'phi_ref': lambda rng: FIXED_EXTRINSICS['phi_ref'],
        'f_ref':   lambda rng: FIXED_EXTRINSICS['f_ref'],
        'lam':     lambda rng: FIXED_EXTRINSICS['lam'],
        'beta':    lambda rng: FIXED_EXTRINSICS['beta'],
        'psi':     lambda rng: FIXED_EXTRINSICS['psi'],
        't_ref':   lambda rng: FIXED_EXTRINSICS['t_ref'],
    }


FIXED_INTRINSICS = {
    'chi1z': 0.0,
    'chi2z': 0.0,
    'inc':   1.0,
    'm1' : 5e5, 
    'm2' : 5e5
}

FIXED_EXTRINSICS = {
    'phi_ref':0.0,                  # in [0, 2π]
    'f_ref':  3e-3,                 # in [0, 0.01] Hz
    'lam':    1.0,                  # in [0, 2π]
    'beta':   0.2,                  # in [-π/2, π/2]
    'psi':    0.5,                  # in [0, π]
    't_ref':  0.475 * YRSID_SI,     # in [0.45, 0.5] * YRSID_SI
    'dist': 60e9*PC_SI
}



def get_prior_masses_only():
    """
    Prior that varies only:
      - m1, m2
    All other parameters (spins, inclination, extrinsics) are fixed to values in
    FIXED_INTRINSICS and FIXED_EXTRINSICS.
    """
    return {
        # parameters of interest
        'm1':     lambda rng: np.exp(rng.uniform(np.log(5e5), np.log(1e6))),
        'm2':     lambda rng: np.exp(rng.uniform(np.log(1e5), np.log(5e5))),

        # fixed intrinsic parameters
        'chi1z':  lambda rng: FIXED_INTRINSICS['chi1z'],
        'chi2z':  lambda rng: FIXED_INTRINSICS['chi2z'],
        'inc':    lambda rng: FIXED_INTRINSICS['inc'],

        # fixed extrinsic parameters
        'dist':    lambda rng: FIXED_EXTRINSICS['dist'],
        'phi_ref': lambda rng: FIXED_EXTRINSICS['phi_ref'],
        'f_ref':   lambda rng: FIXED_EXTRINSICS['f_ref'],
        'lam':     lambda rng: FIXED_EXTRINSICS['lam'],
        'beta':    lambda rng: FIXED_EXTRINSICS['beta'],
        'psi':     lambda rng: FIXED_EXTRINSICS['psi'],
        't_ref':   lambda rng: FIXED_EXTRINSICS['t_ref'],
    }



def get_prior_dist_only():
    """
    Prior that varies only:
      - dist
    All other parameters (spins, inclination, extrinsics) are fixed to values in
    FIXED_INTRINSICS and FIXED_EXTRINSICS.
    """
    return {
        # parameters of interest
        'dist':   lambda rng: rng.uniform(50e9*PC_SI, 300e9*PC_SI),
        
        # fixed intrinsic parameters
        'm1': lambda rng: FIXED_INTRINSICS['m1'],
        'm2': lambda rng: FIXED_INTRINSICS['m2'],
        'chi1z':  lambda rng: FIXED_INTRINSICS['chi1z'],
        'chi2z':  lambda rng: FIXED_INTRINSICS['chi2z'],
        'inc':    lambda rng: FIXED_INTRINSICS['inc'],

        # fixed extrinsic parameters
        'phi_ref': lambda rng: FIXED_EXTRINSICS['phi_ref'],
        'f_ref':   lambda rng: FIXED_EXTRINSICS['f_ref'],
        'lam':     lambda rng: FIXED_EXTRINSICS['lam'],
        'beta':    lambda rng: FIXED_EXTRINSICS['beta'],
        'psi':     lambda rng: FIXED_EXTRINSICS['psi'],
        't_ref':   lambda rng: FIXED_EXTRINSICS['t_ref'],
    }



def get_prior_stellar_lisa(Tobs=YRSID_SI/2):
    # Priors for GW150914-like binaries.
    # ref: https://arxiv.org/pdf/2008.03312
    
    Mpc = 1e6 * PC_SI

    def sample_ordered_masses(rng, lo=10.0, hi=80.0):
        m1 = rng.uniform(lo, hi)
        m2 = rng.uniform(lo, hi)
        return (m1, m2) if m1 >= m2 else (m2, m1)

    return {
        'm1':      lambda rng: sample_ordered_masses(rng)[0],
        'm2':      lambda rng: sample_ordered_masses(rng)[1],
        'chi1z':   lambda rng: rng.uniform(-0.88, 0.88),
        'chi2z':   lambda rng: rng.uniform(-0.88, 0.88),
        'dist':    lambda rng: rng.uniform(100.0*Mpc, 1000.0*Mpc),
        'phi_ref': lambda rng: rng.uniform(0.0, 2.0*np.pi),           
        'f_ref':   lambda rng: rng.uniform(1e-4, 5e-2),               
        'inc':     lambda rng: np.arccos(rng.uniform(-1.0, 1.0)),     
        'lam':     lambda rng: rng.uniform(0.0, 2.0*np.pi),          
        'beta':    lambda rng: np.arcsin(rng.uniform(-1.0, 1.0)),    
        'psi':     lambda rng: rng.uniform(0.0, np.pi),               
        't_ref':   lambda r: r.uniform(0.0, Tobs),    
    }


