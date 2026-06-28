import torch
import numpy as np
import torch.nn.functional as F
from scipy import signal
from scipy.ndimage import gaussian_filter
from scipy.interpolate import CubicSpline
    
def highpass_filter(freq, wavelet, dt, pad=None):
    """Perform high-pass filter to a data or wavelet.

    Args:
        freq (float): Upper limit of the cut-off frequency (in Hz).
        wavelet (array_like): Data or wavelet to be filtered of shape (..., nt), where nt = number of time samples.
        dt (float): Time sampling rate of the data (in s).
        pad (array_like, optional): Padding to the data (before and after, with zeros) before filter. Defaults to None (no padding). 
        See :func:`~torch.nn.functional.pad`.

    Returns:
        array_like: High-pass filtered data.
    """

    if pad is not None:
        wavelet = F.pad(wavelet, pad)
    
    sos = signal.butter(8,  freq / (0.5 * (1 / dt)), 'hp', output='sos')
    wavelet = torch.tensor( signal.sosfiltfilt(sos, wavelet,axis=-1).copy(),dtype=torch.float32)
    if pad is not None:
        if pad[1]:
            wavelet = wavelet[..., pad[0]:-pad[1]]
        else:
            wavelet = wavelet[..., pad[0]:]
        
    return wavelet

def lowpass_filter(freq, wavelet, dt, pad=None):
    """Perform low-pass filter to a data or wavelet.

    Args:
        freq (float): Lower limit of the cut-off frequency (in Hz).
        wavelet (array_like): Data or wavelet to be filtered of shape (..., nt), where nt = number of time samples.
        dt (float): Time sampling rate of the data (in s).
        pad (array_like, optional): Padding to the data (before and after, with zeros) before filter. Defaults to None (no padding). 
        See :func:`~torch.nn.functional.pad`.

    Returns:
        array_like: Low-pass filtered data.
    """
    
    if pad is not None:
        wavelet = F.pad(wavelet, pad)
    sos = signal.butter(8,  freq / (0.5 * (1 / dt)), 'lp', output='sos')
    wavelet = torch.tensor(signal.sosfiltfilt(sos, wavelet,axis=-1).copy(),dtype=torch.float32)
    if pad is not None:
        if pad[1]:
            wavelet = wavelet[..., pad[0]:-pad[1]]
        else:
            wavelet = wavelet[..., pad[0]:]
        
    return wavelet

def bandpass_filter(freqs, wavelet, dt, pad=None):
    """Perform band-pass filter to a data or wavelet.

    Args:
        freqs (array_like): Array, tuple, or list containing upper and lower limits of the cut-off frequency (in Hz).
        wavelet (array_like): Data or wavelet to be filtered of shape (..., nt), where nt = number of time samples.
        dt (float): Time sampling rate of the data (in s).
        pad (array_like, optional): Padding to the data (before and after, with zeros) before filter. Defaults to None (no padding). 
        See :func:`~torch.nn.functional.pad`.

    Returns:
        array_like: Low-pass filtered data.
    """
    
    if pad is not None:
        wavelet = F.pad(wavelet, pad)
    sos = signal.butter(8,  np.array(freqs) / (0.5 * (1 / dt)), 'bp', output='sos')
    wavelet = torch.tensor(signal.sosfiltfilt(sos, wavelet,axis=-1).copy(),dtype=torch.float32)
    if pad is not None:
        if pad[1]:
            wavelet = wavelet[..., pad[0]:-pad[1]]
        else:
            wavelet = wavelet[..., pad[0]:]
        
    return wavelet

def butter_bandpass(flo=None, fhi=None, fs=None, order=8, btype='band'):
    """A component of `bandpass` function."""

    nyq = 0.5 * fs
    if btype == 'band':
        low = flo / nyq
        high = fhi / nyq
        lims = [low, high]
    elif btype == 'low':
        high = fhi / nyq
        lims = high
    elif btype == 'high':
        low = flo / nyq
        lims = low

    #b, a = scipy.signal.butter(order, lims, btype=btype)
    #return b, a
    sos = signal.butter(order, lims, btype=btype, output='sos')
    return sos

def zero_below_freq(dat, fhi, dt, disable=False, reverse=False):
    """ Set zeros on amplitude spectrum of a data below or above specified frequency.

    Args:
        dat (np.ndarray): Data of shape (no, nt), where no = number of offset/channels and nt = number of time samples.
        fhi (float): Threshold frequency (in Hz).
        dt (float): Time sampling rate of the data (in s).
        disable (bool, optional): do nothing, return input data. Defaults to False.
        reverse (bool, optional): when True, set zeros above fhi, otherwise below. Defaults to False.

    Returns:
        np.ndarray: Data with amplitude spectrum below or above specified frequency removed.
    """

    if disable:
        return dat

    h, w = dat.shape[-2:]
    dat_fx = np.fft.rfft(dat, w)
    ff = np.fft.rfftfreq(dat.shape[-1], d=dt)
    if not reverse:
        where_to_zero = np.where(ff < fhi)[0]
    else:
        where_to_zero = np.where(ff >= fhi)[0]
    dat_fx[..., where_to_zero] = 0. + 0. * 1j
    out = np.fft.irfft(dat_fx, w)
    return out

def mutter(d, k, b, r=0, flip=False):
    """Linear muter with Gaussian blur.

    Args:
        d (np.ndarray): Data of shape (no, nt), where no = number of offset/channels and nt = number of time samples.
        k (float): Slope of the line.
        b (float): Intercept of the line
        r (float, optional): Smoothing radius for Gaussian blur. Defaults to 0.
        flip (bool, optional): change masking polarity . Defaults to False.

    Returns:
        np.ndarray: Linearly muted data.
    """

    dat = d.copy()
    no, nt = d.shape[-2:]
    mz = np.repeat(np.arange(nt)[np.newaxis, ...], no, 0)
    mx = np.repeat(np.arange(no)[..., np.newaxis], nt, 1)
    mask = np.ones((no, nt))
    if flip:
        mask[mz > k * mx + b] = 0.
    else:
        mask[mz < k * mx + b] = 0.
    if r > 0:
        mask = gaussian_filter(mask, r)
    if len(d.shape) == 3:
        mask = np.expand_dims(mask, 0)
    return dat * mask

def make_noise_cube(filename, k=3/4, b=0):
    """Read a cube of data from filename, then mute the data part and tile the noise triangle into another 'cube of noise'

    Args:
        filename (np.ndarray): File containing noisy data of shape (ns, no, nt), where ns = number of shots/samples, no = number of offset/channels, 
        and nt = number of time samples.
        k (float, optional): Slope for mutter. Defaults to 3/4.
        b (float, optional): Intercept for mutter. Defaults to 0.

    Returns:
        np.ndarray: Extracted noise cube.
    """

    print(f'Load {filename}')
    c = np.load(filename)
    mask = mutter(np.ones(c.shape[-2:]), k, b)
    c = c * np.expand_dims(1 - mask, 0)
    print(c.shape)

    c = c[: ,:, :int(mask.shape[0] * k)]
    c = np.flip(c[:, ::-1, :], -1) + c
    c = c[...,10:-10]
    c = np.concatenate([c, c], -1)
    print(c.shape)
    return c

class NoiseAdder(torch.utils.data.Dataset):
    """Adds noise to high-frequency data of the input loader"""

    def __init__(self, l1, cube_hf):
        super().__init__()
        self.l1 = l1
        self.cube_hf = cube_hf
        self.cn0, self.cn1, self.cn2 = cube_hf.shape
            
    def __len__(self):
        return len(self.l1)
    
    def get_noise_sample(self, shp):
        idx_h = np.random.randint(self.cn2 - shp[-1] - 1)
        idx_b = np.random.randint(self.cn0)
        
        nhf = np.expand_dims(self.cube_hf[idx_b, :, idx_h:idx_h+shp[-1]], 0)
        
        if np.random.rand() > 0.5:
            nhf = np.flip(nhf, -2)
            
        if np.random.rand() > 0.5:
            nhf = np.flip(nhf, -1)
        return nhf

    def __getitem__(self, item):
        # Get [hs, ls, ms, hf, lf, mf]
        v = self.l1.__getitem__(item)
        hs, ls, us, mods, hf, lf, uf, modf = v
        
        nhf = self.get_noise_sample(v[0].shape)
        hs += nhf
        
        nhf = self.get_noise_sample(v[0].shape)
        hf += nhf
        
        return hs, ls, us, mods, hf, lf, uf, modf

def clip(x, vmin=-1, vmax=1):
    """Clip the the amplitudes of data to the given minimum and maximum values.

    Args:
        x (torch.tensor): Data to be clipped.
        vmin (float, optional): Limit of the minimum value. Defaults to -1.
        vmax (float, optional): Limit of the maximum value. Defaults to 1.

    Returns:
        torch.tensor: Clipped data.
    """

    x = torch.clip(x, min=vmin, max=vmax)
    
    return x

def transform(x, alpha, inv=False):
    """Apply tanh / inverse tanh (atanh) transformation to data.

    Args:
        x (torch.tensor): Data to be transformed.
        alpha (float): Scalar value that controls the "slope" of the tanh function. Choosing larger number will cause more low amplitudes to be boosted.
        inv (bool, optional): If True, apply inverse tanh (atanh) instead. Defaults to False.

    Returns:
        torch.tensor: Transformed data.
    """

    if not inv:
        x = torch.tanh(x * alpha)
    
    elif inv:
        x = torch.atanh(x) / alpha
        
    return x

def calculate_vrms(vp, dh, Npad, NT, dt, tdelay, source_depth):
    """
    This method inputs vp and outputs the vrms. The global parameters in
    common.py are used for defining the depth spacing, source and receiver
    depth etc. This method assumes that source and receiver depths are same.

    The convention used is that the velocity denoted by the interval
    (i, i+1) grid points is given by the constant vp[i+1].

    https://github.com/GeoCode-polymtl/Deep_1D_velocity/

    @params:
    vp (numpy.ndarray) :  1D vp values in meters/sec.
    dh (float) : the spatial grid size
    Npad (int) : Number of absorbing padding grid points over the source
    NT (int)   : Number of time steps of output
    dt (float) : Time step of the output
    tdelay (float): Time before source peak
    source_depth (float) The source depth in meters


    @returns:
    vrms (numpy.ndarray) : numpy array of shape (NT, ) with vrms
                           values in meters/sec.
    """

    NZ = vp.shape[0]

    # Create a numpy array of depths corresponding to the vp grid locations
    depth = np.zeros((NZ,))
    for i in range(NZ):
        depth[i] = i * dh

    # Create a list of tuples of (relative depths, velocity) of the layers
    # following the depth of the source / receiver depths, till the last layer
    # before the padding zone at the bottom
    last_depth = dh * (NZ - Npad - 1)
    rdepth_vel_pairs = [(d - source_depth, vp[i]) for i, d in enumerate(depth)
                        if d > source_depth and d <= last_depth]
    first_layer_vel = rdepth_vel_pairs[0][1]
    rdepth_vel_pairs.insert(0, (0.0, first_layer_vel))

    # Calculate a list of two-way travel times
    t = [2.0 * (rdepth_vel_pairs[index][0] - rdepth_vel_pairs[index - 1][
        0]) / vel
         for index, (_, vel) in enumerate(rdepth_vel_pairs) if index > 0]
    t.insert(0, 0.0)
    total_time = 0.0
    for i, time in enumerate(t):
        total_time += time
        t[i] = total_time

    # The last time must be 'dt' * 'NT', so adjust the lists 'rdepth_vel_pairs'
    # and 't' by cropping and adjusting the last sample accordingly
    rdepth_vel_pairs = [(rdepth_vel_pairs[i][0], rdepth_vel_pairs[i][1]) for
                        i, time in enumerate(t)
                        if time <= NT * dt]
    t = [time for time in t if time <= NT * dt]
    last_index = len(t) - 1
    extra_distance = (NT * dt - t[last_index]) * rdepth_vel_pairs[last_index][
        1] / 2.0
    rdepth_vel_pairs[last_index] = (
        extra_distance + rdepth_vel_pairs[last_index][0],
        rdepth_vel_pairs[last_index][1])
    t[last_index] = NT * dt

    # Compute vrms at the times in t
    vrms = [first_layer_vel]
    sum_numerator = 0.0
    for i in range(1, len(t)):
        sum_numerator += (t[i] - t[i - 1]) * rdepth_vel_pairs[i][1] * \
                         rdepth_vel_pairs[i][1]
        vrms.append((sum_numerator / t[i]) ** 0.5)

    # Interpolate vrms to uniform time grid
    tgrid = np.asarray(range(0, NT)) * dt
    vrms = np.interp(tgrid, t, vrms)
    vrms = np.reshape(vrms, [-1])
    # Adjust for time delay
    t0 = int(tdelay / dt)
    vrms[t0:] = vrms[:-t0]
    vrms[:t0] = vrms[t0]

    # Return vrms
    return vrms

def calc_avg_vrms(vrms, smooth=1):
    """Build a full 2D Vrms profile by stacking fragments of Vrms profile under each shot.

    Args:
        vrms (torch.tensor): Vrms under each shot of shape (ns, nx, nt), where ns = number of shots, nx = number of offsets / channels, 
        and nt = number of time samples.
        smooth (float, optional): How many times the averaged Vrms under each shot should be spreaded. A value of 1 means use the same number with nx.
        Choosing a larger number will spread the average Vrms even more, thereby the stacking result will be smoother. Defaults to 1.

    Returns:
        torch.tensor: The full stacked 2D Vrms profile.
    """

    ns, nx, nt = vrms.size()
    nx = int(nx * smooth)
    vrms = torch.mean(vrms, dim=1).unsqueeze(1).repeat(1, nx, 1)
    tot_len = ns + (nx - 1)
    vel_stack = torch.zeros(ns, tot_len, nt)
    mult = torch.zeros(tot_len, nt)
    for i in range(len(vrms)):
        p0 = i
        a0 = tot_len - nx - i
        vel_stack[i] = torch.nn.functional.pad(vrms[i], (0, 0, p0, a0), "constant", 0)
        mult[i:i+nx] = mult[i:i+nx] + 1

    vel_stack = torch.sum(vel_stack, 0)
    vel_stack = torch.div(vel_stack, mult)
    
    return vel_stack

def nmo_correction(cmp, dt, offsets, velocities): 
    """Perform NMO correction to a CMP gather
        https://wiki.seg.org/wiki/Step-by-step_NMO_correction

    Args:
        cmp (np.ndarray): CMP gather to be corrected of shape (nt, no), where nt = number of time samples and no = number of offsets / channels
        dt (float): Time sampling rate of the data (in s).
        offsets (array_like): The offsets of the CMP of size no. Must be in the same unit as the velocities (m or km).
        velocities (array_like): The NMO velocities of size nt. Must be given in m/s or km/s

    Returns:
        nmo (np.ndarray): The NMO-corrected CMP gather. 
        nmo_stretch (np.ndarray): The stretch of the NMO-corrected CMP gather. 
    """

    nmo = np.zeros_like(cmp) 
    nmo_stretch = np.zeros_like(cmp)
    nsamples = cmp.shape[0] 
    times = np.arange(0, nsamples*dt, dt) 
    for i, t0 in enumerate(times): 
        for j, x in enumerate(offsets): 
            t = reflection_time(t0, x, velocities[i]) 
            amplitude = sample_trace(cmp[:, j], t, dt) 
            if amplitude is not None: 
                nmo[i, j] = amplitude 
            nmo_stretch[i, j] = (t - t0) / (t0 + 1e-20)
    return nmo, nmo_stretch

def reflection_time(t0, x, vnmo): 
    """Calculate the reflection times. A supporting function."""

    t = np.sqrt(t0**2 + x**2/vnmo**2) 
    return t

def sample_trace(trace, time, dt): 
    """Perform interpolation and sample a trace for NMO correction. A supporting function."""

    before = int(np.floor(time/dt)) 
    N = trace.size 
    samples = np.arange(before - 1, before + 3) 
    if any(samples < 0) or any(samples >= N): 
        amplitude = None 
    else: 
        times = dt*samples 
        amps = trace[samples] 
        interpolator = CubicSpline(times, amps) 
        amplitude = interpolator(time) 
    return amplitude

def get_cmp(data, idx, src_x, rec_x):
    """Get a CMP gather from shot gathers.

    Args:
        data (array_like): Shot gathers in shape (ns, no, nt), where ns = number of shots, nx = number of offsets / channels, 
        and nt = number of time samples. 
        idx (int): Index of the CMP gather to be extracted.
        src_x (array_like): Source x positions (in m or km).
        rec_x (_type_): Receiver x positions (in m or km).

    Returns:
        cmpP (array_like): The CMP gather in the given index.
        shot_idx (int): Index of the shot associated with the CMP gather.
    """

    ns, no, nt = data.size()
    max_fold = no
    if idx <= max_fold - 1:
        fold = idx + 1
    else:
        fold = 2*max_fold - idx

    assert idx <= 2*max_fold-1, 'Wrong CMP number!, check that: idx <= 2*no-1'

    cmpP = torch.zeros(fold, nt)
    if idx <= max_fold:
        for J in range(fold):
            cmpP[J, :] = data[idx - J, J, :]
    else:
        for J in range(fold):
            cmpP[J, :] = data[max_fold - J, idx - max_fold + J, :]
            
    cmp_loc = np.linspace(rec_x.flatten()[0], rec_x.flatten()[-1], max_fold*2)
    shot_idx = torch.sort(torch.abs(cmp_loc[idx] - torch.tensor(src_x)), descending=False).indices[0].item()
    return cmpP, shot_idx