#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on April 2 2026

Tools needed for the IFTA

@author: Thomas Jogand-Coulomb
"""

import numpy as np
from numpy import pi


def Density(
    inputPhase,
    levels=7,
    wavelength=262e-9,
    materialIndex=1.5014613746747054,
    n_air=1.0002950541290963
    ):
    """
    Quantize a phase array in [-pi, pi] onto equally spaced phase levels,
    then identify -pi with pi.

    For example, levels=5 gives final output levels:
        [-pi/2, 0, pi/2, pi]

    Parameters
    ----------
    inputPhase : array
        phase array
    levels : int
        number of equally spaced levels initially generated in [-pi, pi]
    wavelength : float
        laser wavelength in meters
    materialIndex : float
        refractive index of the material
    n_air : float
        refractive index of air

    Returns
    -------
    outputPhase : array
        quantized phase array with -pi remapped to pi
    depthStep : float
        thickness step corresponding to one phase increment
    """
    if levels < 2:
        raise ValueError("levels must be at least 2")

    inputPhase = np.asarray(inputPhase, dtype=np.float64)

    # Wrap to [-pi, pi]
    wrapped = (inputPhase + pi) % (2 * pi) - pi

    # Equally spaced levels including both -pi and pi
    phaseDepth = np.linspace(-pi, pi, levels, dtype=np.float64)
    phaseDifference = phaseDepth[1] - phaseDepth[0]

    # Quantize to nearest level
    idx = np.rint((wrapped + pi) / phaseDifference).astype(np.int32)
    idx = np.clip(idx, 0, levels - 1)

    outputPhase = phaseDepth[idx]

    # Remap -pi to pi
    outputPhase[outputPhase == -pi] = pi

    depthStep = phaseDifference * wavelength / (2 * pi) / (materialIndex - n_air)

    return outputPhase, depthStep

'''
def Density2Level(inputPhase, phaseValue, levels = 3, wavelength = 253e-9, materialIndex = 1.5058500198911624, n_air = 1.00030067):
    
    # Check that the operation is possible 
    assert levels > 0 
    
    # Determine the values of the phase that will be separated
    phaseDepth = np.linspace(-pi, pi , levels)
    outputPhase = np.array(inputPhase)
    # Set each phase point in the array to the closest level available
    phaseDifference = np.abs(phaseDepth[1] - phaseDepth[0])
    for phase in phaseDepth: 
        # Find where the array is closest to the given phase depth
        mask = (np.abs(np.subtract(inputPhase, np.ones(inputPhase.shape) * phase)) < phaseDifference/2+1e-9)

        # Apply the mask to set the phase at the given depth when in mask
        outputPhase[mask] = phase
    #print(np.unique(outputPhase)) # test that there are discrete levels
    
    # --- Replacing the central phase difference with the given phase value ---
    outputPhase[(outputPhase == phaseDepth[1])] = phaseValue
    #outputPhase[(outputPhase == phaseDepth[0])] = phaseDepth[2]
    #print(np.unique(outputPhase))
    phaseDifference = np.abs(phaseValue - phaseDepth[0])
    depthStep = phaseDifference  * wavelength / (2*pi) / (materialIndex - n_air)
    
    return outputPhase, depthStep
'''


def Density2Level(inputPhase, phaseValue, wavelength=262e-9,
                  materialIndex=1.5014613746747054, n_air=1.0002950541290963):
    """
    Efficient binary quantization derived from 3-level quantization:
    [-pi, 0, pi] with -pi remapped to pi.
    Final levels are [phaseValue, pi].
    """
    wrapped = (inputPhase + pi) % (2 * pi) - pi

    outputPhase = np.where(np.abs(wrapped) < (pi / 2), phaseValue, pi)

    return outputPhase

