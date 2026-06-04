#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on April 2 2026

Preparing the optics functions for beam propagation

@author: Thomas Jogand-Coulomb
"""

import numpy as np
from numpy import pi
from Padding import fastOn, fastOff
from scipy.fft import fft2, ifft2, fftshift, ifftshift, fftfreq

def Gaussian(sizeFactor = 11, wavelength = 253e-9, w0 = 4e-3,
             extent = [-1.27 * 1e-2, 1.27 * 1e-2], plot = False):
    """
    Creates a Gaussian Beam for use in the Fresnel Optics Propagator

    Parameters
    ----------
    sizeFactor : int, optional
        The power that the size should be raised such that shape = 2^size +1. The default is 11.
    wavelength : float, optional
        Single wavelength of the beam. The default is 253 nm
    w0 : float, optional
        The waist of the curve using 1/e of the amplitude. The default is 4 mm
    extent : array, optional
        Extent of the array to build. The default is set in the globals.
    plot : Bool, optional
        Boolean to choose if plots should be made. The default is False.

    Returns
    -------
    field : np.array
        The complex electric field of the input gaussian beam

    """
    # --- Extracting key paramters ---
    z0 = pi/wavelength * w0**2
    q0 = 1j * z0
    k0 = 2* pi / wavelength
    
    # --- Build a meshgrid to apply the gaussian too ---
    gridSize = 2 ** sizeFactor +1 # if 2n+1 add here
    x_ = np.linspace(extent[0], extent[1], gridSize)
    y_ = np.linspace(extent[0], extent[1], gridSize)
    X, Y = np.meshgrid(x_, y_)
    rSquare = X**2 + Y**2
    
    # --- Creating the gaussian field using complex beam parameter ---    
    field = 1/np.sqrt(q0) * np.exp(- 1j * k0 * rSquare / (2 * q0))
    
    return field


def Propagate(inputBeam, z, wavelength = 253e-9, w0 = 4e-3, padding = 1,
              extent = [-1.27 * 1e-2, 1.27 * 1e-2], plot = False,
              gaussianProp = True, save = '', n= 1.00030067):
    """
    Applying the propagator transfer function to an input Complex Beam 

    Parameters
    ----------
    inputBeam : np.array
        The complex beam to apply the transfer function to
    z : float
        The distance to propagate by
    wavelength : float, optional
        Single wavelength of the beam. The default is 253 nm
    w0 : float, optional
        The waist of the curve using 1/e of the amplitude. The default is 4 mm
    padding : integer, optional
        factor of 2 to pad the array with -> See padding.py. The default is 1.
    extent : array, optional
        Extent of the array to build. The default is set in the globals.
    plot : Bool, optional
        Boolean to choose if plots should be made. The default is False.
    
    References
    ---------
    I) Fourier Optics and Computational Imaging, Kedar Khare, Chap 11
    
    Returns
    -------
    outputBeam : np.array
        Output Beam in real space with no padding after applying the transfer function
    
    """
    ncpu = -1
    # --- Extracting Parameters ---
    k0 = 2 * pi / (wavelength/n)
    
    # --- Step 1 : Transforming the input beam to k-space ---
    # Apply the padding to ensure high quality FFT
    paddedBeam = fastOn(inputBeam, padding)
    kBeam = fftshift(fft2(paddedBeam, workers = ncpu))
    kShape = kBeam.shape[0]
    
    
    # --- Step 2 Apply the propagator --- 
    # Creating k-Space coordinates
    kx_ = fftfreq(kShape, d = (2**(1+padding)) * extent[1]/kShape) # 2**(1+padding) * extent[1]/kShape
    ky_ = fftfreq(kShape, d = (2**(1+padding)) * extent[1]/kShape)
    kx_ = fftshift(kx_)
    ky_ = fftshift(ky_)
    kx, ky = np.meshgrid(kx_, ky_)
    

    # Propagator taken from K Khare (see ref)
    propagator = np.exp(1j * z * np.sqrt(k0**2 - 4 * pi**2 * (kx**2 + ky**2)))
    
    
    #Apply the propagator in k space
    kPadded = kBeam * propagator

    # --- Step 3 : Return to real space ---
    #Return to Cartesian
    outputPadded = ifft2(ifftshift(kPadded), workers = ncpu)
    
    #Remove the padding
    outputBeam = fastOff(outputPadded, padding)
        
    return outputBeam 


def Lens(inputBeam, f, wavelength = 253e-9, w0 = 4e-3, nLens = 1.5058500198911624,
         nProp = 1.00030067, extent = [-1.27 * 1e-2, 1.27 * 1e-2], plot = False):
    """
    Applying a lens transformation to an incoming Complex Beam

    Parameters
    ----------
    inputBeam : np.array
        The complex beam to apply the transfer function to
    f : float
        The focal length of the lens to use (assumed symmetrical in x and y)
    wavelength : float, optional
        Single wavelength of the beam. The default is 253 nm
    w0 : float, optional
        The waist of the curve using 1/e of the amplitude. The default is 4 mm
    extent : array, optional
        Extent of the array to build. The default is set in the globals.
    plot : Bool, optional
        Boolean to choose if plots should be made. The default is False.
        
    References
    ----------
    I) 'Soft x-ray self-seeding simulation methods and their application for 
        the Linac Coherent Light Source', S. Serkez et al.

    Returns
    -------
    outputBeam : np.array
        Outgoing Complex Beam after Lens  transformation

    """
    
    # --- Extracting Parameters --- 
    k0 = 2 * pi / (wavelength) # How do I adapt the wavelength for inside the lens ? 
    
    # --- Adapting the focal length to the propagation medium ---
    if nLens is not None:
        f = f * (1-nLens)/(nProp - nLens)
        #k0 *= nLens#nLens
    
    inputShape = inputBeam.shape
    
    # --- Building the transfer function ---
    x_, y_ = np.linspace(extent[0], extent[1], inputShape[0]), np.linspace(extent[0], extent[1], inputShape[1])
    X, Y = np.meshgrid(x_, y_)
    rSquare = (X**2 + Y**2)
    
    
    #Built using reference I's radius of curvature implementation
    lensShift = np.exp(-1j * k0 * rSquare/(2 * f))
    
    # --- Applying the transfer function in real space ---
    outputBeam = inputBeam * lensShift

    
    return outputBeam
    



def MaskOptics(inputBeam, maskRadius, extent = [-1.27e-2, 1.27e-2]):
    """
    Apply a crude Iris to the beam removing the field outside of the given aperture

    Parameters
    ----------
    inputBeam : np.array
        complex field array containing the beam
    maskRadius : float
        Radius of the aperture to be applied
    extent : list, optional
        Given extent of the array in m. The default is [1.27e-2, 1.27e-2].

    Returns
    -------
    outputBeam : np.array
        complex field array after the aperture is applied

    """
    # --- Extract Data --- 
    inputShape = inputBeam.shape
    outputBeam = np.array(inputBeam) # Create a copy of the beam
    
    # --- Creating a grid to set the aperture to --- 
    x_, y_ = np.linspace(extent[0], extent[1], inputShape[0]), np.linspace(extent[0], extent[1], inputShape[1])
    X, Y = np.meshgrid(x_, y_)
    rSquare = (X**2 + Y**2)
    
    # --- Setting the field to 0 outside of the aperture --- 
    outputBeam[(np.sqrt(rSquare) > maskRadius)] = 0
    
    return outputBeam


def SZP(
    inputFieldShape: int,
    extent: float,          # half-width in meters; x,y in [-extent, extent]
    wavelength: float,
    f: float,
    order: int = 0,
    aperture_radius: float | None = None,
    ):
    """
    Spiral zone plate (Fresnel lens + vortex) phase seed.

    phi = pi * r^2/(lambda f) + ell*theta + phi0  (optionally wrapped to [0,2pi))

    Returns:
      phi: (N,N) phase in radians
      mask: (N,N) bool aperture mask (True inside aperture) if aperture_radius provided else None
    """
    x = np.linspace(-extent, extent, inputFieldShape, endpoint=False)
    X, Y = np.meshgrid(x, x, indexing="xy")
    r2 = X**2 + Y**2
    theta = np.arctan2(Y, X)

    phi = (np.pi / (wavelength * f)) * r2 + order * theta


    phi = np.mod(phi, 2*np.pi)

    mask = None
    if aperture_radius is not None:
        mask = (r2 <= aperture_radius**2)
        phi = np.where(mask, phi, 0.0)

    return phi



def makePhase(seed, alphas, f0, inputFieldShape, wavelength, mask = 1.27e-2, extent = [-1.27e-2, 1.27e-2]):
    """
    Generates the phase mask for each propagation

    Parameters 
    ----------
    seed : int
        seed input for the np.random.seed()
    alphas : np.array
        list of i floats [0,1] that determine the weights of the SZP of order i
    f0 : float
        focal length of the SZP of order i

    Returns
    -------
    phase : np.array
        Outputs the phase mask to be used for propagation
    """

    rng = np.random.default_rng(seed)

    if isinstance(inputFieldShape, int):
        nx = ny = inputFieldShape
    else:
        nx, ny = inputFieldShape

    phase = rng.random((nx, ny)) * np.pi * alphas[0]

    if f0 == 0:
        return phase

    half_width = extent[1]
    for i in range(1, len(alphas)):
        order = i - 1
        szp = SZP(
            inputFieldShape=nx,
            extent=half_width,
            wavelength=wavelength,
            f=f0,
            order=order,
            aperture_radius=mask,
        )
        phase += alphas[i] * szp

    return phase


def InitializePropagator(inputBeam, z, wavelength = 253e-9, padding = 1,
                         extent = [-1.27 * 1e-2, 1.27 * 1e-2], nProp = 1, workers = 1):
    """
    Applying the propagator transfer function to an input Complex Beam 

    Parameters
    ----------
    inputBeam : np.array
        The complex beam to apply the transfer function to
    z : float
        The distance to propagate by
    wavelength : float, optional
        Single wavelength of the beam. The default is 253 nm
    w0 : float, optional
        The waist of the curve using 1/e of the amplitude. The default is 4 mm
    padding : integer, optional
        factor of 2 to pad the array with -> See padding.py. The default is 1.
    extent : array, optional
        Extent of the array to build. The default is set in the globals.
    plot : Bool, optional
        Boolean to choose if plots should be made. The default is False.

    References
    ---------
    I) Fourier Optics and Computational Imaging, Kedar Khare, Chap 11

    Returns
    -------
    outputBeam : np.array
        Output Beam in real space with no padding after applying the transfer function

    """
    
    # --- Extracting Parameters ---
    k0 = 2 * pi / (wavelength/nProp)
    
    # --- Step 1 : Transforming the input beam to k-space ---
    #Apply the padding to ensure high quality FFT
    paddedBeam = fastOn(inputBeam, padding)
    kBeam = fftshift(fft2(paddedBeam, workers = workers))
    kShape = kBeam.shape[0]
    

    # --- Step 2 Apply the propagator --- 
    #Creating k-Space coordinates
    kx_ = fftfreq(kShape, d = (2**(1+padding)) * extent[1]/kShape)
    ky_ = fftfreq(kShape, d = (2**(1+padding)) * extent[1]/kShape)
    
    kx_ = fftshift(kx_)
    ky_ = fftshift(ky_)
    kx, ky = np.meshgrid(kx_, ky_)
    kSquare = kx**2 + ky**2
    

    #Propagator taken from K Khare (see ref)
    propagator = np.exp(1j * z * np.sqrt(k0**2 - 4 * pi**2 * (kx**2 + ky**2)))
    
    return propagator

def InitializeLens(inputBeam, f, wavelength = 253e-9, nLens = None, nProp = 1,
                   extent = [-1.27 * 1e-2, 1.27 * 1e-2], plot = False):
    """
    Applying a lens transformation to an incoming Complex Beam

    Parameters
    ----------
    inputBeam : np.array
        The complex beam to apply the transfer function to
    f : float
        The focal length of the lens to use (assumed symmetrical in x and y)
    wavelength : float, optional
        Single wavelength of the beam. The default is 253 nm
    w0 : float, optional
        The waist of the curve using 1/e of the amplitude. The default is 4 mm
    extent : array, optional
        Extent of the array to build. The default is set in the globals.
    plot : Bool, optional
        Boolean to choose if plots should be made. The default is False.
        
    References
    ----------
    I) 'Soft x-ray self-seeding simulation methods and their application for 
        the Linac Coherent Light Source', S. Serkez et al.

    Returns
    -------
    outputBeam : np.array
        Outgoing Complex Beam after Lens  transformation

    """
    
    # --- Extracting Parameters --- 
    k0 = 2 * pi / (wavelength)
    inputShape = inputBeam.shape

    # --- Adapting the focal length to the propagation medium ---
    if nLens != None:
        f = f * (1-nLens)/(nProp - nLens)
        #k0 *= nLens
    
    # --- Building the transfer function ---
    x_, y_ = np.linspace(extent[0], extent[1], inputShape[0]), np.linspace(extent[0], extent[1], inputShape[1])
    X, Y = np.meshgrid(x_, y_)
    rSquare = (X**2 + Y**2)

    #Built the lens transfer function using Serkez's radius of curvature implementation
    lensShift = np.exp(-1j * k0 * rSquare/(2 * f))
    
    return lensShift


def Map4LevelTo2Binaries(phase):
    """
    Map a 4 discrete level phase plate (levels = 5) to two separate
    binary phase plates
    This assumes that the diffraction from propagation through glass and air is negligeable

    Parameters
    ----------
    phase : np.array
        The phase extracted from the IFTA
        Assumes a phase plate with unique levels : -pi/2, 0, pi/2, pi

    Returns
    -------
    phi1 : np.array
        the first phase plate
    """

    phi1 = np.zeros_like(phase)
    phi2 = np.zeros_like(phase)

    # For a phase shift of pi/2
    phi1[np.isclose(phase,  pi/2)] = pi/2

    # For a phase shift of -pi/2
    phi1[np.isclose(phase, -pi/2)] = pi/2
    phi2[np.isclose(phase, -pi/2)] = pi

    # For a phase shift of pi
    phi2[np.isclose(phase,  pi)]   = pi


    return phi1, phi2



if __name__ == "__main__":
    print('Optics Functions')