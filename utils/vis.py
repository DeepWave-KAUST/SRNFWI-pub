import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
from scipy import signal
import copy
from utils.processing import butter_bandpass

def plot_spectrum(shot, dt, title='', fmax=None, ax=None, filtered_freq=None, xlabel='Frequency (Hz)'):
    """Plot the frequency spectrum of a data.

    Args:
        shot (np.ndarray): Array of shape (no, nt), where no = number of offset/channels and nt = number of time samples.
        dt (float): Time sampling rate of the data (in s).
        title (str, optional): Plot title. Defaults to ''.
        fmax (float, optional): Maximum frequency to be considered (in Hz). Defaults to None.
        ax (:class:`~matplotlib.axes.Axes`, optional): Plot to existing matplotlib axis. Defaults to None.
        filtered_freq (float, optional): Plot vertical line that marks cut-off frequency (in Hz) of a filter. Defaults to None.
        xlabel (str, optional): X-axis label of the plot. Defaults to 'Frequency (Hz)'.
    """

    if ax is None:
        fig, ax = plt.subplots(1, 1)
    shot = shot.transpose(0, 1)
    ps = np.sum(np.abs(np.fft.fft(shot)) ** 2, axis=-2); freqs = np.fft.fftfreq(len(ps), dt); idx = np.argsort(freqs)
    causal = int(len(ps) // 2); freqs, ps = freqs[idx], ps[idx]; freqs = freqs[-causal:]; ps = ps[-causal:]; freqs = freqs[freqs < (fmax if fmax else np.max(freqs))]; 
    n = len(freqs); 
    ax.plot(freqs[:n], ps[:n], label=title); 
    ax.set_xlim([0, 30])
    if filtered_freq is not None:
        ax.axvline(filtered_freq, color='r', linestyle='--',
                   label='Filtered freq.'.format(filtered_freq))
        ax.legend(loc='best')
        xt = ax.get_xticks()
        xt = np.append(xt, freq)
        xtl = [int(xt_i) for xt_i in xt]
        xtl[-1] = str(freq)
        ax.set_xticks(xt)
        ax.set_xticklabels(xtl)
    ax.set_xlabel(xlabel); 
    ax.set_ylabel('Amplitude'); # ax.grid(True);

def del_key(d, key):
    """Remove key(s) of a dictionary."""

    if not isinstance(key, list):
        key = [key]
    r = copy.deepcopy(dict(d))
    for k in key:
        if k in r.keys():
            del r[k]
    return r

def plot_filters(rules, dt, fmax=None, title='', exclude=None, fedge=None):
    """Plot frequency response of a set of filters."""

    print(rules)
    fs = 1 / dt
    fig1, ax1 = plt.subplots()
    if exclude:
        for key in exclude:
            rules = del_key(rules, key)

    for mode, rule in rules.items():
        #b, a = butter_bandpass(fs=fs, **rule)
        #w, h = scipy.signal.freqz(b, a)
        sos = butter_bandpass(fs=fs, **rule)
        w, h = signal.sosfreqz(sos)
        w_ = (fs * 0.5 / np.pi) * w
        nfmax = len(w_[w_ < fmax])
        ax1.plot(w_[:nfmax], abs(h[:nfmax]), label="%s" % mode)
    if fedge is not None:
        fedge = w_[w_ < fedge]
        ax1.vlines(fedge[-1], 0, 1, colors='r', linestyles='--')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Gain')
    plt.grid(True)
    plt.legend(loc='best')
    if title:
        plt.title(title)

def plot_model(v, title='', axis='on', colorbar=True, cax_label='km/s', figsize=None, cmap='RdBu_r', ax=None, dpi=None, **kwargs): 
    """Plot a velocity model"""
    
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        if dpi:
            fig.set_dpi(dpi)
            
    im = ax.imshow(v, cmap=cmap, **kwargs); 
    plt.axis(axis)
    ax.set_title(title); 
    ax.invert_yaxis();
    if colorbar:
        divider = make_axes_locatable(ax); cax = divider.append_axes("right", size="5%", pad=0.05);
        plt.colorbar(im, cax=cax, label=cax_label);