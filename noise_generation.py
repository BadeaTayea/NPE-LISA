import numpy as np
import matplotlib.pyplot as plt
from scipy.signal.windows import hann
from scipy.signal import welch
import scipy as sp

def generate_noise(N, dt, sens_mat, seed=None, verification_plot=False, time_domain_plot = False, plot_lables=None):
    """
    Generate instrumental noise for LISA.
    
    Parameters:
    - dt: dt is the sampling interval, i.e., the time between two samples (The sampling rate would be 1/dt)
    - N: N is the number of samples in your original time-domain signal
    - sens_mat: Stock Sensitivity Models (eg. [A1TDISens, E1TDISens, T1TDISens])
    - seed: Random seed for the reproducibility of the noise generation
    - verification_plot: If True, it will plot the generated noise in frequency domain and compare it with the templates
    - time_domain_plot: If True, it will plot the generated noise in time domain
    - plot_lables: Labels for the plots
    
    Returns:
    - noise: Generated noise array
    """
    
    if seed is not None:
        np.random.seed(seed)

    noises = []
    for sens_fn in sens_mat.sens_mat:
        noise = np.fft.irfft(np.random.normal(0.0, np.sqrt(sens_fn))
                             +1j * np.random.normal(0.0, np.sqrt(sens_fn))
                            ) /np.sqrt(dt*4/N)  # Normalization factor
        noises.append(noise) 
    noises = np.array(noises)
    
    # To check if our generated noises are correct, conert them to frequency domain and plot them against our templates.
    if verification_plot:
        plot_noise(noises, dt, sens_mat, plot_lables=plot_lables)

    # Plot the generated noise in time domain if specified
    if time_domain_plot:
        time_vector = np.linspace(0, N*dt, N-1)
        for i in range(len(noises)):
            if plot_lables is None:
                plt.plot(time_vector, noises[i])
            else:
                plt.plot(time_vector, noises[i], label = plot_lables[i].removesuffix('TDISens'))
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.grid(True)
        plt.legend(loc = 'upper right')
        plt.show()

    return noises