#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on April 2 2026

Functions to support the IFTA implementation in the Genetic Algorithm

@author: Thomas Jogand-Coulomb
"""

import numpy as np 
from numpy import pi
from IFTA_Tools import Density, Density2Level
from Padding import fastOn, fastOff
import pyfftw
import time
import multiprocessing
import gc
from scipy.fft import fftfreq
from PhaseSeed import makePhase


# module-level cache
_FFTW_PLAN_CACHE = {}

def get_fftw_plans(shape, axes=(0,1), dtype="complex64", threads=1, flags=("FFTW_PATIENT",)):
    """
    Return (a, b, fft_forward, fft_backward) for a given shape/threads/flags.
    Cached so repeated calls do NOT replan.
    """
    if threads is None:
        threads = 1

    key = (shape, axes, np.dtype(dtype).str, threads, tuple(flags))
    if key in _FFTW_PLAN_CACHE:
        return _FFTW_PLAN_CACHE[key]
    t0 = time.perf_counter()
    a = pyfftw.empty_aligned(shape, dtype=dtype)
    b = pyfftw.empty_aligned(shape, dtype=dtype)

    fft_forward = pyfftw.FFTW(
        a, b, axes=axes, direction="FFTW_FORWARD", flags=flags, threads=threads
    )
    fft_backward = pyfftw.FFTW(
        b, a, axes=axes, direction="FFTW_BACKWARD", flags=flags, threads=threads
    )
    t1 = time.perf_counter()
    print(f"FFTW planning took {t1 - t0:.3f} seconds")
    _FFTW_PLAN_CACHE[key] = (a, b, fft_forward, fft_backward)
    return _FFTW_PLAN_CACHE[key]

    
def IFTA_1(inputField, target, steps, z0, f, z, seeds, iteration,
         nProp, nLens, extent, size, wavelength, focals, alphas, betas,
         propagatorForward, propagatorBackward, propagatorForward0, propagatorBackward0,
         lensShiftForward, lensShiftBackward, mask = 2*1.27e-2, fftw_threads = 1, dtype = 'complex64'):
    """
    Phase 1 of the Genetic Algorithm IFTA
    
    Optical Iterative Fourier Transform Algorithm 
    Produces Phase Masks for Phase Plate Simulations

    Parameters
    ----------
    inputField : np.array
        The input beam's complex field 
    iteration : int, optional
        The number of iterations for the IFTA. The default is 30.
    target : np.array, optional
        Target Array that wants to be achieved after focusing. 
        The default is None which creates a 50% truncated Guassian
    size : int, optional
        Creates additional padding for more precise Fourier Transforms. 
        The int sets the array to the next fast power of 2
        The default is 0 which keeps the array the same size
    plot : Bool, optional
        Plots the outputs. The default is False.
    SSE: Bool, optional
        Performs an Normalized Sum Squared Error Analysis on the data
        as a goodness of fit test. The default is False.
    save : string, optional
        filepath location for saving. The default is '' where the file will not be saved.

    Returns
    -------
    phase : np.array
        Outputs the phase mask used for the phase plate

    """
    # --- Intialising parameters --- 
    inputAmplitude = np.abs(inputField).astype(np.dtype(dtype), copy=True)
    
    #phase = np.angle(np.array(inputField))
    k_max = 350000
    padding = size

    # Create the initial phase using the linear combination of SZP
    phase = makePhase(np.array(seeds), alphas, betas, focals, inputField.shape, wavelength, mask = mask, extent = extent)
    phase = np.array(phase, dtype=np.dtype(dtype), copy=True)
    # ––– Initialising the target amplitude –––
    if target is None:
        raise ValueError('No target was chosen')
        #target = superTruncGaussian(inputField, trunc = 50) #60 #returns an intensity
    target = np.sqrt(target)
    
    
    # ––– Preparing the FFTWs for the IFTA –––––––––––––––––––––––––––––––––
    # allocate two aligned arrays for in-place FFTW
    # Get cached plans (no replanning after first time in this process)
    a, b, fft_forward, fft_backward = get_fftw_plans(
        shape = propagatorForward.shape,
        axes = (0,1),
        dtype = np.dtype(dtype),
        threads = fftw_threads, #multiprocessing.cpu_count()
        flags = ("FFTW_MEASURE",),
    )
    
    
    # --- Preparing mask for Real Lens ---
    x_, y_ = np.linspace(extent[0], extent[1], inputField.shape[0]), np.linspace(extent[0], extent[1], inputField.shape[1])
    X, Y = np.meshgrid(x_, y_)
    rSquare = (X**2 + Y**2)
    
    ###################### Adapted to 1/2 inch lens #########################
    outsideLens = (np.sqrt(rSquare) >= mask) # 1.27e-2/2 for 1/2 inch 
    #########################################################################

    # ––– Determine the bandpass filter mask for the padded beam –––
    # To remove high freq noise due to the FFT
    kx_ = 2*pi*fftfreq(propagatorForward.shape[0], d = (2**(1+padding)) * extent[1]/inputAmplitude.shape[0]) 
    ky_ = 2*pi*fftfreq(propagatorForward.shape[1], d = (2**(1+padding)) * extent[1]/inputAmplitude.shape[1])
    #kx_ = fftshift(kx_)
    #ky_ = fftshift(ky_)
    kx, ky = np.meshgrid(kx_, ky_)
    Ks  = np.sqrt(kx**2 + ky**2)
    bandpass = (Ks>k_max)


    for i in range(iteration):
        
        # ––– Input the initial Intensity and keep the varying phase –––
        field = inputAmplitude * np.exp(1j * phase)
        
        # ––– Single Lens Optic Propagation –––
        if z0 != None:
            # Propagate the beam to the lens
            if size != 0:
                a[:] = fastOn(field, size)
            else:
                a[:] = field
            kPadded = fft_forward()
            kPadded *= propagatorForward0
            kPadded[bandpass] = 0+1j*0
            a[:] = kPadded
            outputPadded = fft_backward()
            if size != 0:
                field = fastOff(outputPadded, size)
            else:
                field = outputPadded
            
        
        # ––– Propagate to Fourier Plane –––
        # Apply the forward lens shift to the beam
        field *= lensShiftForward
        
        # Propagate the beam to the lens' Focal Plane 
        if size != 0:
            a[:] = fastOn(field, size)
        else:
            a[:] = field
        kPadded = fft_forward()
        kPadded *= propagatorForward
        kPadded[bandpass] = 0+1j*0
        a[:] = kPadded
        outputPadded = fft_backward()
        if size != 0:
            field = fastOff(outputPadded, size)
        else:
            field = outputPadded
        
        
        # ––– Replace the intensity with the target intensity –––
        
        phase = np.angle(field) #Find the new phase after FFT
        if i == int(iteration - 1):
            fieldOut = np.array(field) # Save the field at the output of the last iteration to run diagnosticts
        field = target * np.exp(1j * phase)
        
        # ––– Transform back to Carthesian –––
        
        # Undoing the propagation
        if size != 0:
            a[:] = fastOn(field, size)
        else:
            a[:] = field
        kPadded = fft_forward()
        kPadded *= propagatorBackward
        kPadded[bandpass] = 0+1j*0
        a[:] = kPadded
        outputPadded = fft_backward()
        if size != 0:
            field = fastOff(outputPadded, size)
        else:
            field = outputPadded
        # Undoing the lens transformation
        field *= lensShiftBackward
        # ––– Single Lens Optic Propagation –––
        if z0 != None:
            # Propagate the beam to the lens
            if size != 0:
                a[:] = fastOn(field, size)
            else:
                a[:] = field
            kPadded = fft_forward()
            kPadded *= propagatorBackward0
            kPadded[bandpass] = 0+1j*0
            a[:] = kPadded
            outputPadded = fft_backward()
            if size != 0:
                field = fastOff(outputPadded, size)
            else:
                field = outputPadded
        
        # ––– Collect the new phase –––
        phase = np.angle(field)
        
        # ––– Adjusting the phase to error –––
        if steps == 3:
                phase = Density2Level(phase, 0, wavelength=wavelength, n_air=nProp, materialIndex=nLens)
        elif steps != None: #Sets the phase to discrete levels through rounding error
            phase, thickness = Density(phase, levels = steps, wavelength=wavelength, n_air=nProp, materialIndex=nLens)
            
        
        phase[outsideLens] = 0
        gc.collect()
       
        
                
    return phase, fieldOut


def clear_fftw_plan_cache():
    _FFTW_PLAN_CACHE.clear()


def IFTA_2(
    inputField,
    inputPhase,
    target,
    steps,
    z0,
    f,
    z,
    randomSeed,
    iteration,
    nProp,
    nLens,
    extent,
    size,
    wavelength,
    propagatorForward,
    propagatorBackward,
    propagatorForward0,
    propagatorBackward0,
    lensShiftForward,
    lensShiftBackward,
    mask=1.27e-2,
    fftw_threads=1,
):
    """
    Phase 2 of the Genetic Algorithm IFTA.

    Optical Iterative Fourier Transform Algorithm using an externally supplied
    initial phase mask, typically obtained from a selected Phase-1 candidate
    plus a perturbation.

    Parameters
    ----------
    inputField : np.array
        The input beam's complex field
    inputPhase : np.array
        Initial phase mask used to start the refinement
    target : np.array
        Target intensity profile in the Fourier plane
    steps : int or None
        Number of discrete phase levels used for quantization
    z0 : float or None
        Propagation distance before the lens; if None, this stage is skipped
    f : float
        Lens focal length
    z : float
        Propagation distance after the lens
    randomSeed : int
        Included for interface compatibility; not used directly here
    iteration : int
        Number of IFTA iterations
    nProp : float
        Refractive index of the propagation medium
    nLens : float
        Refractive index of the lens material
    extent : list or tuple
        Spatial extent of the field array
    size : int
        Padding factor for the FFT propagation
    wavelength : float
        Beam wavelength in meters
    propagatorForward : np.array
        Precomputed forward propagator after the lens
    propagatorBackward : np.array
        Precomputed backward propagator after the lens
    propagatorForward0 : np.array or None
        Precomputed forward propagator before the lens
    propagatorBackward0 : np.array or None
        Precomputed backward propagator before the lens
    lensShiftForward : np.array
        Precomputed forward lens phase shift
    lensShiftBackward : np.array
        Precomputed backward lens phase shift
    mask : float, optional
        Aperture radius used to zero the phase outside the lens
    fftw_threads : int, optional
        Number of FFTW threads to use per worker

    Returns
    -------
    phase : np.array
        Final optimized phase mask
    fieldOut : np.array
        Final field at the Fourier plane from the last forward pass
    """
    # --- Initializing parameters ---
    inputAmplitude = np.abs(inputField)
    phase = np.array(inputPhase, dtype=np.float64, copy=True)
    k_max = 350000
    padding = size

    # --- Initializing the target amplitude ---
    if target is None:
        raise ValueError("No target was chosen")
    target = np.sqrt(target)

    # --- Preparing the FFTWs ---
    a, b, fft_forward, fft_backward = get_fftw_plans(
        shape=propagatorForward.shape,
        axes=(0, 1),
        dtype="complex128",
        threads=fftw_threads,
        flags=("FFTW_MEASURE",),
    )

    # --- Preparing mask for real lens ---
    x_ = np.linspace(extent[0], extent[1], inputField.shape[0])
    y_ = np.linspace(extent[0], extent[1], inputField.shape[1])
    X, Y = np.meshgrid(x_, y_)
    rSquare = X**2 + Y**2

    outsideLens = (np.sqrt(rSquare) >= mask)

    # --- Determine the bandpass filter mask for the padded beam ---
    kx_ = 2 * pi * fftfreq(
        propagatorForward.shape[0],
        d=(2 ** (1 + padding)) * extent[1] / inputAmplitude.shape[0],
    )
    ky_ = 2 * pi * fftfreq(
        propagatorForward.shape[1],
        d=(2 ** (1 + padding)) * extent[1] / inputAmplitude.shape[1],
    )
    kx, ky = np.meshgrid(kx_, ky_)
    Ks = np.sqrt(kx**2 + ky**2)
    bandpass = (Ks > k_max)

    for i in range(iteration):

        # --- Input the initial intensity and keep the varying phase ---
        field = inputAmplitude * np.exp(1j * phase)

        # --- Single-lens optic propagation before the lens ---
        if z0 is not None:
            if size != 0:
                a[:] = fastOn(field, size)
            else:
                a[:] = field

            kPadded = fft_forward()
            kPadded *= propagatorForward0
            kPadded[bandpass] = 0.0 + 1j * 0.0
            a[:] = kPadded

            outputPadded = fft_backward()
            if size != 0:
                field = fastOff(outputPadded, size)
            else:
                field = outputPadded

        # --- Propagate to Fourier plane ---
        field *= lensShiftForward

        if size != 0:
            a[:] = fastOn(field, size)
        else:
            a[:] = field

        kPadded = fft_forward()
        kPadded *= propagatorForward
        kPadded[bandpass] = 0.0 + 1j * 0.0
        a[:] = kPadded

        outputPadded = fft_backward()
        if size != 0:
            field = fastOff(outputPadded, size)
        else:
            field = outputPadded

        # --- Replace the intensity with the target intensity ---
        phase = np.angle(field)
        if i == int(iteration - 1):
            fieldOut = np.array(field)

        field = target * np.exp(1j * phase)

        # --- Transform back to Cartesian ---
        if size != 0:
            a[:] = fastOn(field, size)
        else:
            a[:] = field

        kPadded = fft_forward()
        kPadded *= propagatorBackward
        kPadded[bandpass] = 0.0 + 1j * 0.0
        a[:] = kPadded

        outputPadded = fft_backward()
        if size != 0:
            field = fastOff(outputPadded, size)
        else:
            field = outputPadded

        field *= lensShiftBackward

        # --- Single-lens optic propagation before the lens on return ---
        if z0 is not None:
            if size != 0:
                a[:] = fastOn(field, size)
            else:
                a[:] = field

            kPadded = fft_forward()
            kPadded *= propagatorBackward0
            kPadded[bandpass] = 0.0 + 1j * 0.0
            a[:] = kPadded

            outputPadded = fft_backward()
            if size != 0:
                field = fastOff(outputPadded, size)
            else:
                field = outputPadded

        # --- Collect the new phase ---
        phase = np.angle(field)

        # --- Adjusting the phase to fabrication levels ---
        if steps == 3:
            phase, thickness = Density2Level(phase, 0, levels=steps)
        elif steps is not None:
            phase, thickness = Density(
                phase,
                levels=steps,
                wavelength=wavelength,
                n_air=nProp,
                materialIndex=nLens,
            )

        phase[outsideLens] = 0
        gc.collect()

    return phase, fieldOut