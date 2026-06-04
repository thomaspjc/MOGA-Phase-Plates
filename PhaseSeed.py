#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on April 2 2026

Functions to build the phase seed in the IFTA

Uses a linear combination of Spiral Zone Plate (SZP) to create the seed

@author: Thomas Jogand-Coulomb
"""

import numpy as np
from numpy import pi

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



def makePhase(seeds, alphas, betas, focals, inputFieldShape, wavelength, mask = 1.27e-2, extent = [-1.27e-2, 1.27e-2]):
    """
    Generates the phase mask for each propagation

    Parameters 
    ----------
    seeds : int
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

    if isinstance(inputFieldShape, int):
        nx = ny = inputFieldShape
    else:
        nx, ny = inputFieldShape

    phase = np.zeros((nx, ny))
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        phase += rng.random((nx, ny)) * np.pi * alphas[i]

    half_width = extent[1]
    for i in range(0, len(betas)):
        if focals[i]: #Will continue if not exactly 0
            szp = SZP(
                inputFieldShape=nx,
                extent=half_width,
                wavelength=wavelength,
                f=focals[i],
                order=i,
                aperture_radius=mask,
            )
            phase += betas[i] * szp

    return phase



def Perturbation(phase, seed, amplitude):
    """
    Applies the perturbation to the phase plate
    
    Parameters
    ----------
    phase : np.array
        phaseplate mask [-pi, pi]
    seed : int
        random seed that the perturbation will be based on
    amplitude : float
        amplitude of the perturbation added to the phase mask 

    Returns
    -------
    phasePerturbed : np.array
        phase with applied perturbation
    """

    rng = np.random.default_rng(int(seed))
    perturbation = (2.0 * rng.random(phase.shape) - 1.0) * float(amplitude)

    phasePerturbed = phase + perturbation

    return phasePerturbed