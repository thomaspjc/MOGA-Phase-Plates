#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on April 2 2026

Targets for IFTA

@author: Thomas Jogand-Coulomb
"""

import numpy as np 

def superTruncGaussian(inputBeam, targetRadius = (1.2/2)*1e-3, n = 1, trunc = 50,
                       extent = [-1.27 * 1e-2, 1.27 * 1e-2]):
    """
    Generates an array with the intensity pattern of a truncated super Gaussian beam transverse profile
    This function is used in association with GSA to be used as a target
    
    Parameters
    ----------
    inputBeam : np.array
        This input is used to set the size of the output target
    w0 : float, optional
        DESCRIPTION. The default is set in the globals.
    n : float, optional
        The power the Gaussian should be raised to before truncation. 
        The default is 1 no increase in power
    trunc : float, optional
        The truncation as a percentage of the beam waist w0. The default is None for no truncation
        For instance trunc = 80 would set the values R > 0.8 * w0 to 0
    extent : np.array, optional
        Extent of the array to build. The default is set in the globals.

    Returns
    -------
    intensity : np.array
        Transverse Intensity pattern of a Truncated Super Gaussian Beam

    """
    
    shape = inputBeam.shape[0]
    
    x_ = np.linspace(extent[0], extent[1], shape)
    y_ = np.linspace(extent[0], extent[1], shape)
    X, Y = np.meshgrid(x_, y_)
    rSquare = (X**2 + Y**2)
    # Setting the waist such that the beam intenisty is cut at the trunc percentage
    sigma = targetRadius / (2*np.sqrt(2*np.log(100/trunc))) * 2 * np.sqrt(2)
    intensity = np.abs(np.exp(-(rSquare/ (2*sigma**2))**n))**2

    if trunc != None: 
        intensity[intensity < trunc * np.max(intensity) / 100] = 0
        area = np.sum((intensity>0)) # (intensity>1e-5)
        radius = np.sqrt(area / np.pi) * (2*extent[1]/intensity.shape[1])
        print('Target Diameter:', 2*radius *1e3 , 'mm')
    
    return intensity

def flatTop(inputBeam, w0 = 11.1/2*1e-3, extent = 2*np.array([-1.27 * 1e-2, 1.27 * 1e-2])):
    
    # --- Extracting data ---
    shape = inputBeam.shape[0]
    
    # --- Building the Circular array ---
    x_ = np.linspace(extent[0], extent[1], shape)
    y_ = np.linspace(extent[0], extent[1], shape)
    X, Y = np.meshgrid(x_, y_)
    rSquare = (X**2 + Y**2)
    Intensity = np.ones([int(shape), int(shape)])
    Intensity[(np.sqrt(rSquare) > w0)] = 0
    Intensity /= np.sum(Intensity)

    return Intensity