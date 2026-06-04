#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on April 2 2026

Objective Functions for the Genetic Algorithm

@author: Thomas Jogand-Coulomb
"""

import numpy as np 
from scipy.fft import next_fast_len


###########################################################################
# ———————————————————— Objective 1 : Sum Squared Error ————————————————————
###########################################################################



def SSE(target, intensity, eps=1e-30):
    """
    Relative squared error after optimal scalar rescaling of the image.
    Good when shape matters more than absolute intensity normalization.

    Parameters
    ----------
    target : array
        array representing the target beam (intensity)
    intensity : array
        array representing the beam's intensity in the FP 
    eps : float
        To avoid division by zero

    Returns
    -------
    SSE : float
        Normalized Summed Squared Error between the two arrays
    """
    
    target = np.asarray(target, dtype=np.float64)
    image = np.asarray(intensity, dtype=np.float64)

    a = np.sum(image * target) / (np.sum(image * image) + eps)
    diff = a * image - target

    return np.log(np.sum(diff * diff) / (np.sum(target * target) + eps))



###########################################################################
# —————————————————— Objective 2 : Characteristic Speckle —————————————————
###########################################################################

def speckle_size_from_field_fast(
    field,
    extent=(-1.27e-2, 1.27e-2),
    truncRadius=6e-4,
    clip=0.7,
    *,
    pad=True,
    use_next_fast_len=True,
    threshold_mode="1/e",   # "1/e" or "fwhm"
    threshold_value=None,   # override numeric threshold
    subtract_mean=True,
    normalize_ac=True,
    return_autocorr=False,
    cache=None,
    eps=1e-30,
    ):
    """
    Fast characteristic speckle-size estimator from a complex field using
    FFT-based autocorrelation and radial averaging.
    Good when a robust and efficient speckle metric is needed inside the GA.

    Parameters
    ----------
    field : array
        complex field array at the plane of interest
    extent : tuple
        spatial extent of the field array in meters
    truncRadius : float
        radius of the region of interest used for the speckle calculation
    clip : float
        factor multiplying truncRadius to define the cropped ROI
    pad : bool
        whether to use padded FFTs for linear autocorrelation
    use_next_fast_len : bool
        whether to pad to FFT-friendly sizes for improved speed
    threshold_mode : str
        threshold rule used to define the characteristic speckle size
        ("1/e" or "fwhm")
    threshold_value : float or None
        manual threshold override for the radial autocorrelation profile
    subtract_mean : bool
        whether to subtract the ROI mean before autocorrelation
    normalize_ac : bool
        whether to normalize the autocorrelation so that its peak is 1
    return_autocorr : bool
        whether to return the full 2D autocorrelation array
    cache : dict or None
        cache used to reuse precomputed radial binning arrays across calls
    eps : float
        to avoid division by zero

    Returns
    -------
    speckle_radius_m : float
        characteristic speckle radius in meters
    ac : array or None
        2D autocorrelation array if requested, otherwise None
    r_values_m : array
        radial coordinate values in meters
    radial_profile : array
        radially averaged autocorrelation profile
    """

    field = np.asarray(field)
    if field.ndim != 2:
        raise ValueError("field must be a 2D array")

    ny_full, nx_full = field.shape
    if ny_full != nx_full:
        raise ValueError("field must be square for this implementation")

    # Pixel size
    pixel_size = (float(extent[1]) - float(extent[0])) / nx_full

    # Intensity
    intensity = np.abs(field) ** 2

    # ---- centered ROI crop ----
    cy = ny_full // 2
    cx = nx_full // 2
    r_pix = max(1, int(round(clip * truncRadius / pixel_size)))

    y0 = max(0, cy - r_pix)
    y1 = min(ny_full, cy + r_pix)
    x0 = max(0, cx - r_pix)
    x1 = min(nx_full, cx + r_pix)

    roi = intensity[y0:y1, x0:x1].astype(np.float64, copy=False)

    # Normalize ROI energy
    roi_sum = roi.sum()
    roi = roi / (roi_sum + eps)

    if subtract_mean:
        roi = roi - roi.mean()

    # ---- FFT autocorrelation ----
    ny, nx = roi.shape

    if pad:
        sy = 2 * ny - 1
        sx = 2 * nx - 1
        if use_next_fast_len:
            sy = next_fast_len(sy)
            sx = next_fast_len(sx)
        fft_shape = (sy, sx)
    else:
        fft_shape = (ny, nx)

    F = np.fft.rfft2(roi, s=fft_shape)
    ac = np.fft.irfft2(F * np.conjugate(F), s=fft_shape)
    ac = np.fft.fftshift(ac)

    if pad:
        sy, sx = fft_shape
        y_start = (sy - ny) // 2
        x_start = (sx - nx) // 2
        ac = ac[y_start:y_start + ny, x_start:x_start + nx]

    if normalize_ac:
        ac = ac / (ac.max() + eps)

    # ---- cached radial binning helpers ----
    key = None
    if cache is not None:
        key = ("radial_bins", ac.shape)

    if cache is not None and key in cache:
        cached = cache[key]
        r_flat = cached["r_flat"]
        counts = cached["counts"]
    else:
        ny_ac, nx_ac = ac.shape
        cy_ac = ny_ac // 2
        cx_ac = nx_ac // 2

        y = (np.arange(ny_ac) - cy_ac)[:, None]
        x = (np.arange(nx_ac) - cx_ac)[None, :]

        r_int = np.sqrt(y * y + x * x).astype(np.int32)
        r_flat = r_int.ravel()
        counts = np.bincount(r_flat)

        if cache is not None:
            cache[key] = {
                "r_flat": r_flat,
                "counts": counts,
            }

    ac_flat = ac.ravel()
    sums = np.bincount(r_flat, weights=ac_flat)
    radial_profile = sums / np.maximum(counts, 1)

    # ---- threshold selection ----
    if threshold_value is None:
        mode = threshold_mode.lower()
        if mode in ("1/e", "1overe", "oneovere"):
            threshold_value = 1.0 / np.e
        elif mode in ("fwhm", "halfmax", "half"):
            threshold_value = 0.5
        else:
            raise ValueError(
                "threshold_mode must be '1/e' or 'fwhm', unless threshold_value is provided."
            )

    # ---- first crossing with sub-bin interpolation ----
    idx = np.flatnonzero(radial_profile <= threshold_value)

    if idx.size == 0:
        speckle_radius_m = np.nan
    else:
        i = int(idx[0])
        if i == 0:
            r_pix_est = 0.0
        else:
            y1p = radial_profile[i - 1]
            y2p = radial_profile[i]
            if y2p == y1p:
                frac = 0.0
            else:
                frac = (threshold_value - y1p) / (y2p - y1p)
            r_pix_est = (i - 1) + np.clip(frac, 0.0, 1.0)

        speckle_radius_m = r_pix_est * pixel_size

    r_values_m = np.arange(radial_profile.size, dtype=np.float64) * pixel_size

    if not return_autocorr:
        ac = None

    return speckle_radius_m, ac, r_values_m, radial_profile



###########################################################################
# ———————————————— Objective 3 : k-Space RMS of Phase Plate ———————————————
# Minimizing this will increase the size of the features in the phase plate
#                   and avoid noise for better frabrication
###########################################################################

def phaseplate_kspace_second_moment(
    phase: np.ndarray,
    extent=(-1.27e-2, 1.27e-2),
    *,
    use_phasor: bool = True,
    remove_dc: bool = True,
    normalize_power: bool = True,
    return_details: bool = False,
):
    """
    Compute the (RMS) second moment of k-space for a phase plate pattern.

    Goal: minimize k_rms = sqrt(<k^2>) to suppress high spatial frequencies,
    which tends to increase feature size (smoother mask) and reduce fabrication-noise sensitivity.

    Parameters
    ----------
    phase : (Ny,Nx) ndarray
        Phase mask in radians. This should be the *realizable* mask (after quantization/boxing/aperture).
    extent : (xmin,xmax) or (halfwidth_neg, halfwidth_pos)
        Spatial extent used to infer pixel pitch (meters). If you use symmetric extent, pass (-L, +L).
        Pixel size: dx = (extent[1]-extent[0]) / Nx
    use_phasor : bool
        If True, analyze u = exp(1j*phase) rather than raw phase.
        Recommended to avoid artificial high-k from 2π wrapping.
    remove_dc : bool
        If True, subtract mean of u (or phase) before FFT so DC doesn't dominate.
    normalize_power : bool
        If True, use normalized spectral weights: P / sum(P). Good for comparability.
    return_details : bool
        If True, also return k2_mean and optionally the radial summary.

    Returns
    -------
    k_rms : float
        sqrt(<k^2>) in rad/m.
    k2_mean : float (optional)
        <k^2> in (rad/m)^2
    """
    phase = np.asarray(phase)
    if phase.ndim != 2:
        raise ValueError("phase must be a 2D array")

    Ny, Nx = phase.shape

    # --- build the field we measure spectral content of ---
    if use_phasor:
        u = np.exp(1j * phase)
        if remove_dc:
            u = u - np.mean(u)
        # complex FFT
        U = np.fft.fft2(u)
        P = (U.real * U.real + U.imag * U.imag)  # |U|^2 without extra temporaries
    else:
        x = phase.astype(np.float64, copy=False)
        if remove_dc:
            x = x - np.mean(x)
        # real FFT is slightly faster, but we need full k-grid anyway; keep it simple
        U = np.fft.fft2(x)
        P = np.abs(U) ** 2

    # --- k grids (rad/m) ---
    # Your code uses symmetric extent like [-L, L], so dx = (2L)/N
    dx = (float(extent[1]) - float(extent[0])) / Nx
    dy = (float(extent[1]) - float(extent[0])) / Ny

    kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing="xy")
    K2 = KX * KX + KY * KY

    denom = P.sum()
    if denom <= 0:
        k2_mean = np.nan
        k_rms = np.nan
    else:
        if normalize_power:
            k2_mean = float((K2 * P).sum() / denom)
        else:
            # same result as above if you divide by denom later; keep branch for clarity
            k2_mean = float((K2 * P).sum() / denom)

        k_rms = float(np.sqrt(k2_mean))

    if return_details:
        return k_rms, k2_mean
    return k_rms


###########################################################################
# ——————————————— Objective 4 : Zeroth Order Transmission —————————————————
###########################################################################

def zerothOrder(phase, field):
    """
    Determines the intensity of the DC field that is transmitted to the FP
    Uses the faster method described in :
    https://www.sciencedirect.com/topics/mathematics/diffraction-efficiency?

    Parameters
    ----------
    phase : np.array
        phaseplate mask [-pi, pi]
    field : np.array
        input beam field that is already masked

    Returns
    -------
    intensity : float
        intensity of the transmitted DC component

    """
    amplitude = np.sum(np.exp(1j * phase) * field)

    intensity = np.abs(amplitude)**2

    return intensity


###########################################################################
# ——————————— Objective 5 : Zeroth Order Fabrication Tolerance ————————————
###########################################################################

def phaseFromDepth(depth, wavelength = 262e-9, nUVFS = 1.5014613746747054, nAIR = 1.0002950541290963):
    """
    Convert an etch depth into the corresponding optical phase shift.
    Useful for estimating fabrication-induced phase errors from depth errors.

    Parameters
    ----------
    depth : float
        etch depth in meters
    wavelength : float
        wavelength of the light in meters
    nUVFS : float
        refractive index of UV fused silica
    nAIR : float
        refractive index of air

    Returns
    -------
    phase : float
        optical phase shift in radians corresponding to the depth
    """
    
    return depth * 2 * np.pi * (nUVFS - nAIR) / (wavelength)

'''  
# Old Tolerance evluation
def zerothOrderTolerance(phase, field, tolerance = 10e-9):
    """
    Determines the intensity of the DC field that is transmitted to the FP
    This is tested for a phase plate that has an error in depth etch of 10nm
    Uses the faster method described in :
    https://www.sciencedirect.com/topics/mathematics/diffraction-efficiency?
    
    Parameters
    ----------
    phase : np.array
        phaseplate mask [-pi, pi]
    field : np.array
        input beam field that is already masked
    tolerance : float
        Error in etching depth to test for 

    Returns
    -------
    intensity : float
        intensity of the transmitted DC component

    """

    # ——— Determine the new phase plate for the etching error ———
    phaseTolerance = phase * (1 - np.ones(phase.shape) * phaseFromDepth(tolerance) / np.max(phase))
    
    # ——— Determine the zeroth order intensity with the tolerance error ———
    intensity = zerothOrder(phaseTolerance, field)
    
    return intensity
'''

def fit_ax2_plus_b_coefficient(x, y):
    """
    Fast least-squares fit of y = a*x^2 + b.
    Returns the fitted a and b.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    u = x * x
    n = float(len(x))

    Su = np.sum(u)
    Suu = np.sum(u * u)
    Sy = np.sum(y)
    Suy = np.sum(u * y)

    denom = n * Suu - Su * Su
    if denom == 0:
        return np.nan, np.nan

    a = (n * Suy - Su * Sy) / denom
    b = (Suu * Sy - Su * Suy) / denom

    return float(a), float(b)


def zerothOrderTolerance(phase, field, tolerance=10e-9, x_samples=None):
    """
    Evaluate zeroth-order intensity over 4 tolerance points in [0, tolerance],
    fit y = a*x^2 + b, and return a.
    """
    
    x_samples = np.linspace(0.0, tolerance, 4, dtype=np.float64)

    y_samples = np.empty_like(x_samples)

    max_phase = np.max(phase)
    if max_phase == 0:
        return np.inf

    inv_max_phase = 1.0 / max_phase

    for i, depth_error in enumerate(x_samples):
        phase_scale = 1.0 - phaseFromDepth(depth_error) * inv_max_phase
        phase_tolerance = phase * phase_scale
        y_samples[i] = zerothOrder(phase_tolerance, field)

    a, _ = fit_ax2_plus_b_coefficient(x_samples, y_samples)

    if not np.isfinite(a):
        return np.inf

    return a




###########################################################################
# ———————————————— Objective 5 : SEE of Truncated Profile —————————————————
###########################################################################

def SSE_Profile(
    target,
    intensity,
    targetRadius=11.1/2*1e-3,
    extent=(-2*1.27e-2, 2*1.27e-2),
    *,
    cache=None,
    eps=1e-30,
    ):
    """
    Relative squared error after optimal scalar rescaling, but only inside
    the circular target ROI of radius targetRadius.

    Parameters
    ----------
    target : array
        Target intensity array.
    intensity : array
        Beam intensity array to compare against the target.
    targetRadius : float
        Radius of the circular ROI in meters.
    extent : tuple
        Spatial extent of the array in meters, assumed symmetric or at least
        consistent with the target/intensity arrays.
    cache : dict or None
        Optional dictionary for caching the circular ROI mask.
    eps : float
        Small number to avoid division by zero.

    Returns
    -------
    sse_roi : float
        Log normalized squared error inside the circular ROI.
    """
    target = np.asarray(target, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)

    if target.shape != intensity.shape:
        raise ValueError("target and intensity must have the same shape")
    if target.ndim != 2:
        raise ValueError("target and intensity must be 2D arrays")

    ny, nx = target.shape

    # --- Build or reuse circular ROI mask ---
    key = None
    if cache is not None:
        key = ("SSE_truncated_roi_mask", target.shape, float(extent[0]), float(extent[1]), float(targetRadius))

    if cache is not None and key in cache:
        mask = cache[key]
    else:
        x = np.linspace(extent[0], extent[1], nx, dtype=np.float64)
        y = np.linspace(extent[0], extent[1], ny, dtype=np.float64)
        X, Y = np.meshgrid(x, y, indexing="xy")
        mask = (X*X + Y*Y) <= targetRadius**2

        if cache is not None:
            cache[key] = mask

    # --- Restrict to ROI ---
    t_roi = target[mask]
    i_roi = intensity[mask]

    # --- Optimal rescaling, same spirit as your full-array SSE ---
    a = np.sum(i_roi * t_roi) / (np.sum(i_roi * i_roi) + eps)
    diff = a * i_roi - t_roi

    return np.log(np.sum(diff * diff) / (np.sum(t_roi * t_roi) + eps))