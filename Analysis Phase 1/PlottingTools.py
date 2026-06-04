#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 22 10:12:02 2025

Stanford ColorMap and other Plotting tools

@author: thomas
"""

import numpy as np
import matplotlib.pyplot as plt
from numpy import pi
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.colors import ListedColormap
import matplotlib.gridspec as gridspec
from cmocean import cm as cmo
from matplotlib.ticker import ScalarFormatter
import h5py
from scipy.optimize import curve_fit
from scipy.special import erf
from matplotlib.colors import to_rgb
from scipy.fft import fft2, ifft2, fftshift
from scipy.signal import correlate2d


def StanfordColormap():
    
    
    # Define the Stanford colors
    raw = {
    'Dark Sky': "#016895",
    'Sky':  "#4298B5",
    #'Bay':   "#6FA287",
    #'Palo Verde':     "#279989",
    'Palo Verde Light':  "#59B3A9",
    'Poppy Light' : "#F9A44A",
    'Illuminating' : "#FEDD5C",
    #'Illuminating Light' : "#FFE781",
    'Stanford Red Light' : "#B83A4B",
    'Stanford Cardinal Red': "#8C1515"
    }
    
    stanford_colors = {name: to_rgb(h) for name, h in raw.items()}
    
    # Define the key color positions in the colormap
    positions = [0.0, 0.2, 0.3, 0.5, 0.7, 0.93, 1]
    
    # Define the colors corresponding to each position
    color_list = [
        stanford_colors['Dark Sky'],
        stanford_colors['Sky'],
        #stanford_colors['Bay'],
        #stanford_colors['Palo Verde'],
        stanford_colors['Palo Verde Light'],
        stanford_colors['Illuminating'],
        stanford_colors['Poppy Light'],
        
        #stanford_colors['Illuminating Light'],
        stanford_colors['Stanford Red Light'],
        stanford_colors['Stanford Cardinal Red']

    ]
    
    # Create a LinearSegmentedColormap
    stanford_colormap = LinearSegmentedColormap.from_list("stanford_jet", list(zip(positions, color_list)))
    return stanford_colormap

def Centroid(im):
    # Find the indices of all non-zero elements
    im = im/np.sum(im)
    
    # Get the corresponding intensities
    non_zero_indices = np.argwhere(im > np.max(im)/1000)
    intensities = im[(im > np.max(im)/1000)]
    
    
    # Calculate the total intensity
    total_intensity = np.sum(intensities)

    # Calculate the weighted sum of the indices
    weighted_sum = (non_zero_indices * intensities[:, np.newaxis]).sum(axis=0)
    
    # Calculate the centroid coordinates
    centroid_row, centroid_col = weighted_sum / total_intensity
    return int(round(centroid_row)), int(round(centroid_col))




'''def generateData(r, sigma, a):
    np.random.seed(0)
    yTrue = truncGaussianModel(r, sigma, a)
    yData = yTrue + 0.01 * np.random.normal(size=len(r))
    return yData, yTrue'''





def plotBeam(field, extent = [-1.27e-2, 1.27e-2], fitCut = True, title = "Fresnel Beam after Propagation",
             truncRadius = 6e-4, maxROI = 220):
    
    # --- Extract the Globals --- 
    stanford_colormap = StanfordColormap()
    pixelSize = 2 * extent[1] / field.shape[0]
    
    # --- Centering the beam and reducing the ROI ---
    #Should keep the grid unchanged aka not moving the 0 of the grid 
    
    # Extract the centroid position
    xCentroid, yCentroid = Centroid(np.abs(field)**2) 

    '''# Extract the vertical and horizontal cuts
    fieldHorizontal, fieldVertical = field[int(xCentroid), :], field[:, int(yCentroid)] 
    
    # Determine the ROI 
    normIntensity = np.abs(field)**2 / np.sum(np.abs(field)**2)
    minValueV, minValueH = np.max(np.abs(fieldVertical)**2), np.max(np.abs(fieldHorizontal)**2)

    maskPlot = (np.abs(fieldVertical)**2 / np.sum(np.abs(fieldVertical)**2) > minValueV) | (
        np.abs(fieldHorizontal)**2 / np.sum(np.abs(fieldHorizontal)**2) > minValueH)

    maskTruth = np.sum(maskPlot)'''

    #maxROI = np.min([xCentroid, yCentroid, maskTruth])
    #maxROI = 220
    fieldROI = field[int(xCentroid-maxROI): int(xCentroid+maxROI), int(yCentroid-maxROI):int(yCentroid+maxROI)]
    
    


    
    # --- Extract the transverse Intensity cut --- 
    cutIntensityROI = np.abs(field[int(xCentroid-maxROI): int(xCentroid+maxROI), int(yCentroid)])**2
    norm = np.sum(cutIntensityROI)
    # --- Determine the FWHM | 1/e2 of the beam --- 
    
    
    # --- Initialising the fit functions ---
    def fitData(xSpace, yData):
        """
        Fit the erf_model to the provided data.

        Parameters:
        x_data : array-like
            Input data.
        y_data : array-like
            Output data to fit.

        Returns:
        popt : array
            Optimized parameters.
        pcov : 2D array
            Covariance of the optimized parameters.
        """
        initial_guess = [0.509593e-3]  # Initial parameter guesses
        popt, pcov = curve_fit(truncGaussianModel, xSpace, yData, p0=initial_guess)
        return popt, pcov
    
    def truncGaussianModelSlice(r, sigma):
        '''
        Truncated Gaussian Intensity formula

        Parameters
        ----------
        r : TYPE
            DESCRIPTION.
        sigma : TYPE
            DESCRIPTION.
        a : TYPE, optional
            DESCRIPTION. The default is 0.6e-3.

        Returns
        -------
        TYPE
            DESCRIPTION.

        '''
        a = truncRadius
        if truncRadius == None:
            a = 0.6e-3

        A_T = 1/(sigma * (erf(a/(np.sqrt(2)*sigma)) - erf(-a/(np.sqrt(2)*sigma)))) * np.sqrt(2/np.pi)
        model = A_T * np.exp(-r**2 / (2*sigma**2)) 

        return model

    def truncGaussianModel(r, sigma):
        '''
        Truncated Gaussian Intensity formula

        Parameters
        ----------
        r : TYPE
            DESCRIPTION.
        sigma : TYPE
            DESCRIPTION.
        a : TYPE, optional
            DESCRIPTION. The default is 0.6e-3.

        Returns
        -------
        TYPE
            DESCRIPTION.

        '''
        a = truncRadius
        if truncRadius == None:
            a = 0.6e-3
        
        A_T = 1/(sigma * (erf(a/(np.sqrt(2)*sigma)) - erf(-a/(np.sqrt(2)*sigma)))) * np.sqrt(2/np.pi)
        model = A_T * np.exp(-r**2 / (2*sigma**2)) 

        return model / np.sum(model)
    
    
    # --- Fitting the data to the trunc-Gaussian Model ---
    if fitCut == True:
        # Creating x values
        truncROI = int(truncRadius / pixelSize)
        xSpaceTrunc = np.linspace(-truncRadius, truncRadius, int(2*truncROI+1)) #2*truncROI+1

        
        cutIntensityTruncROIFit = np.abs(field[int(xCentroid-truncROI):int(xCentroid+truncROI+1), int(yCentroid)])**2
        #Changing the normalization to match the fit
        norm = np.sum(cutIntensityTruncROIFit)
        cutIntensityROINormFit = cutIntensityTruncROIFit / norm
        
        # Creating a truncGaussian Fit
        popt, pcov = fitData(xSpaceTrunc, cutIntensityROINormFit)
        print(popt, pcov)
        model = truncGaussianModelSlice(xSpaceTrunc, *popt)
        
        # --- Determine the cut ---
        sigma = popt[0]
        print(sigma)
        a = truncRadius
        A_T = 1/(sigma * (erf(a/(np.sqrt(2)*sigma)) - erf(-a/(np.sqrt(2)*sigma)))) * np.sqrt(2/np.pi)

        cutPercent = model[-1] / A_T * 100
        uncertaintyCP = np.abs(cutPercent * truncRadius**2 / sigma **3 * np.sqrt(pcov[0][0]))
        print('Cut Percent', cutPercent, '±', uncertaintyCP)

        #cutPercent = np.min(model) / np.max(model) * 100
        
        
        
    
    # --- Plotting ---
    # Extracting the necessary parameters

    plotExtent = [-pixelSize * (maxROI + (field.shape[0]/2 - xCentroid)), pixelSize * (maxROI + (field.shape[0]/2 - xCentroid))]

    # Creating the figure 
    fig = plt.figure(figsize=(12, 8))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1, 0.5])
    ax1 = fig.add_subplot(gs[0,0])
    ax2 = fig.add_subplot(gs[0,1])
    ax3 = fig.add_subplot(gs[0,2])
    ax4 = fig.add_subplot(gs[1,:])
    
    # Plotting the Phase of the beam
    Phase = ax1.imshow(np.angle(fieldROI), cmap = cmo.curl,
                      extent = [plotExtent[0], plotExtent[1], plotExtent[0], plotExtent[1]])
    
    ax1.set_title("Phase")
    fig.colorbar(Phase, ax = ax1, orientation = 'horizontal')
    ax1.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    ax1.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
    ax1.set_xlabel('Beam size (m)')
    ax1.set_ylabel('Beam size (m)')
    
    # Plotting the Amplitude of the beam
    Amplitude = ax2.imshow(np.abs(fieldROI), cmap = cmo.curl
                      , extent = [plotExtent[0], plotExtent[1], plotExtent[0], plotExtent[1]])
    ax2.set_title("Amplitude")
    fig.colorbar(Amplitude, ax = ax2, orientation = 'horizontal')
    ax2.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    ax2.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
    ax2.set_xlabel('Beam size (m)')
    
    # Plotting the Intensity of the beam
    Intensity = ax3.imshow(np.abs(fieldROI)**2, cmap = stanford_colormap,
                           extent = [plotExtent[0], plotExtent[1], plotExtent[0], plotExtent[1]])
    ax3.set_title("Intensity")
    fig.colorbar(Intensity, ax = ax3, orientation = 'horizontal')
    ax3.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    ax3.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
    ax3.set_xlabel('Beam size (m)')
    
    # Plotting the Cut Intensity Profile of the beam
    xPlot = np.linspace(plotExtent[0], plotExtent[1], len(cutIntensityROI))
    cutIntensityROINorm = cutIntensityROI/norm
    ax4.plot(xPlot, cutIntensityROINorm)
    #ax4.plot(xSpaceTrunc, cutIntensityROINormFit) #Changed briefly for testing

    # Formatting the axes
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((-4, 4))
    ax4.xaxis.set_major_formatter(formatter)
    ax4.yaxis.set_major_formatter(formatter)
    ax4.set_title("Center cut of the Intensity of the propagated beam")
    ax4.set_xlabel('Beam size (m)')
    ax4.set_ylabel('Normalized Intensity')
    
    if fitCut == True:
        # Overlaying the cut-Gaussian fit 
        ax4.plot(xSpaceTrunc, model/np.sum(model), 'r--')
        
        # Adding a text box giving the cutPercentage for the truncGaussian Fit ---
        cutString = f'Cut Percentage = {cutPercent:.3g}%'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax4.text(0.75, 0.9, cutString, transform=ax4.transAxes, fontsize=14,
                verticalalignment='top', bbox=props)
        
        
    # --- Extra decoration ---
    # Plotting the expected truncation radius
    if truncRadius != None:
        ax4.axvline(-truncRadius,linestyle = '--', color = 'k', alpha = 0.5)
        ax4.axvline(truncRadius,linestyle = '--', color = 'k', alpha = 0.5)
    
    # Adding a title
    fig.suptitle(title, size = 20)
    
    # Extra Arrangements
    fig.tight_layout()
    plt.plot()
    return

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import ScalarFormatter
from scipy.optimize import curve_fit
from scipy.special import erf
from cmocean import cm as cmo


def plotBeamClean(
    field,
    extent=(-1.27e-2, 1.27e-2),
    *,
    fitCut=True,
    title="Fresnel Beam after Propagation",
    truncRadius=6e-4,
    maxROI=220,
    phase_cmap=None,
    amplitude_cmap=None,
    intensity_cmap=None,
):
    """
    Cleaner version of plotBeam with:
      - ROI centered on centroid
      - correct spatial coordinates
      - optional center-cut truncated-Gaussian fit
      - concise plotting structure

    Parameters
    ----------
    field : 2D complex ndarray
        Complex beam field.
    extent : tuple/list
        Full-field spatial extent (xmin, xmax) in meters.
    fitCut : bool
        Whether to fit the center cut to a truncated Gaussian model.
    title : str
        Figure title.
    truncRadius : float or None
        Truncation radius used in the fit and guide lines.
    maxROI : int
        Half-width of the cropped ROI in pixels.
    phase_cmap, amplitude_cmap, intensity_cmap : matplotlib colormap or None
        Optional colormaps. If None, defaults are used.

    Returns
    -------
    result : dict
        Dictionary containing ROI data, centroid, cut, and fit results.
    """
    if field.ndim != 2:
        raise ValueError("field must be a 2D array")

    if phase_cmap is None:
        phase_cmap = cmo.curl
    if amplitude_cmap is None:
        amplitude_cmap = cmo.curl
    if intensity_cmap is None:
        intensity_cmap = StanfordColormap()

    intensity_full = np.abs(field) ** 2
    ny, nx = field.shape
    pixelSize = (float(extent[1]) - float(extent[0])) / nx

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _centroid_from_intensity(im):
        im = np.nan_to_num(im, nan=0.0)
        total = np.sum(im)
        if total <= 0:
            return ny // 2, nx // 2

        yy, xx = np.indices(im.shape)
        yc = np.sum(yy * im) / total
        xc = np.sum(xx * im) / total
        return int(round(yc)), int(round(xc))

    def _safe_crop_bounds(center, half_width, nmax):
        lo = max(0, center - half_width)
        hi = min(nmax, center + half_width)
        return lo, hi

    def _trunc_gaussian_slice(r, sigma, a):
        """
        1D truncated Gaussian intensity profile normalized over [-a, a].
        """
        denom = sigma * (erf(a / (np.sqrt(2) * sigma)) - erf(-a / (np.sqrt(2) * sigma)))
        A_T = np.sqrt(2 / np.pi) / denom
        return A_T * np.exp(-(r**2) / (2 * sigma**2))

    def _fit_trunc_gaussian_center_cut(cut, pixel_size, trunc_radius):
        """
        Fit center cut over [-trunc_radius, trunc_radius] to y ~ truncated Gaussian.
        Returns fit dictionary.
        """
        if trunc_radius is None:
            return None

        truncROI = int(round(trunc_radius / pixel_size))
        if truncROI < 2:
            return None

        center_idx = len(cut) // 2
        lo = max(0, center_idx - truncROI)
        hi = min(len(cut), center_idx + truncROI + 1)

        cut_fit = cut[lo:hi].astype(np.float64, copy=False)
        norm_fit = np.sum(cut_fit)
        if norm_fit <= 0:
            return None

        y_fit = cut_fit / norm_fit
        x_fit = (np.arange(lo, hi) - center_idx) * pixel_size

        def model(r, sigma):
            return _trunc_gaussian_slice(r, sigma, trunc_radius) / np.sum(
                _trunc_gaussian_slice(x_fit, sigma, trunc_radius)
            )

        p0 = [max(trunc_radius / 2, pixel_size)]
        popt, pcov = curve_fit(model, x_fit, y_fit, p0=p0, maxfev=20000)

        sigma = float(popt[0])
        sigma_err = float(np.sqrt(pcov[0, 0])) if pcov.size else np.nan

        model_unnorm = _trunc_gaussian_slice(x_fit, sigma, trunc_radius)
        model_norm = model_unnorm / np.sum(model_unnorm)

        A_T = _trunc_gaussian_slice(np.array([0.0]), sigma, trunc_radius)[0]
        cutPercent = 100.0 * model_unnorm[-1] / A_T

        if sigma > 0 and np.isfinite(sigma_err):
            uncertaintyCP = abs(cutPercent * trunc_radius**2 / sigma**3 * sigma_err)
        else:
            uncertaintyCP = np.nan

        return {
            "sigma": sigma,
            "sigma_err": sigma_err,
            "pcov": pcov,
            "x_fit": x_fit,
            "y_fit": y_fit,
            "model": model_norm,
            "cut_percent": float(cutPercent),
            "cut_percent_err": float(uncertaintyCP),
            "truncROI": truncROI,
        }

    # ------------------------------------------------------------------
    # Centroid and ROI
    # ------------------------------------------------------------------
    yc, xc = _centroid_from_intensity(intensity_full)

    y0, y1 = _safe_crop_bounds(yc, maxROI, ny)
    x0, x1 = _safe_crop_bounds(xc, maxROI, nx)

    fieldROI = field[y0:y1, x0:x1]
    phaseROI = np.angle(fieldROI)
    ampROI = np.abs(fieldROI)
    intROI = np.abs(fieldROI) ** 2

    # ROI-centered physical coordinates
    x_coords_roi = (np.arange(x0, x1) - xc) * pixelSize
    y_coords_roi = (np.arange(y0, y1) - yc) * pixelSize
    image_extent = [x_coords_roi[0], x_coords_roi[-1], y_coords_roi[0], y_coords_roi[-1]]

    # Full center cut through centroid
    cutIntensity = intensity_full[y0:y1, xc].astype(np.float64, copy=False)
    cut_ycoords = (np.arange(y0, y1) - yc) * pixelSize

    norm_cut = np.sum(cutIntensity)
    cutIntensityNorm = cutIntensity / norm_cut if norm_cut > 0 else cutIntensity

    fit_result = None
    if fitCut:
        fit_result = _fit_trunc_gaussian_center_cut(cutIntensity, pixelSize, truncRadius)

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(12, 8))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1, 0.55], figure=fig)

    ax_phase = fig.add_subplot(gs[0, 0])
    ax_amp = fig.add_subplot(gs[0, 1])
    ax_int = fig.add_subplot(gs[0, 2])
    ax_cut = fig.add_subplot(gs[1, :])

    ims = [
        ax_phase.imshow(phaseROI, cmap=phase_cmap, extent=image_extent, origin="lower"),
        ax_amp.imshow(ampROI, cmap=amplitude_cmap, extent=image_extent, origin="lower"),
        ax_int.imshow(intROI, cmap=intensity_cmap, extent=image_extent, origin="lower"),
    ]
    axs = [ax_phase, ax_amp, ax_int]
    titles = ["Phase", "Amplitude", "Intensity"]

    for ax, im, ttl in zip(axs, ims, titles):
        ax.set_title(ttl)
        ax.set_xlabel("Beam size (m)")
        if ax is ax_phase:
            ax.set_ylabel("Beam size (m)")
        ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
        ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
        fig.colorbar(im, ax=ax, orientation="horizontal")

    # Cut plot
    ax_cut.plot(cut_ycoords, cutIntensityNorm, lw=1.8, label="Center cut")

    if fit_result is not None:
        ax_cut.plot(
            fit_result["x_fit"],
            fit_result["model"],
            "r--",
            lw=2,
            label=r"Truncated Gaussian fit",
        )

        cutString = f"Cut Percentage = {fit_result['cut_percent']:.3g}%"
        props = dict(boxstyle="round", facecolor="wheat", alpha=0.6)
        ax_cut.text(
            0.75,
            0.9,
            cutString,
            transform=ax_cut.transAxes,
            fontsize=14,
            verticalalignment="top",
            bbox=props,
        )

    if truncRadius is not None:
        ax_cut.axvline(-truncRadius, linestyle="--", color="k", alpha=0.5)
        ax_cut.axvline(truncRadius, linestyle="--", color="k", alpha=0.5)

    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((-4, 4))
    ax_cut.xaxis.set_major_formatter(formatter)
    ax_cut.yaxis.set_major_formatter(formatter)
    ax_cut.set_title("Center cut of the Intensity of the propagated beam")
    ax_cut.set_xlabel("Beam size (m)")
    ax_cut.set_ylabel("Normalized Intensity")
    if fit_result is not None:
        ax_cut.legend()

    fig.suptitle(title, fontsize=20)
    fig.tight_layout()

    return {
        "fig": fig,
        "centroid_pixels": (yc, xc),
        "pixel_size": pixelSize,
        "fieldROI": fieldROI,
        "phaseROI": phaseROI,
        "ampROI": ampROI,
        "intROI": intROI,
        "cut_x": cut_ycoords,
        "cut_y": cutIntensityNorm,
        "fit": fit_result,
    }


def plotBeamFlatTop(field, extent = [1.27e-2, 1.27e-2], fitCut = True, title = "Fresnel Beam after Propagation",
             truncRadius = 6e-4, maxROI = 220):
    
    # --- Extract the Globals --- 
    stanford_colormap = StanfordColormap()
    pixelSize = 2 * extent[1] / field.shape[-2]
    
    # --- Centering the beam and reducing the ROI ---
    #Should keep the grid unchanged aka not moving the 0 of the grid 
    
    # Extract the centroid position
    xCentroid, yCentroid = Centroid(np.abs(field)**2) 

    fieldROI = field[int(xCentroid-maxROI): int(xCentroid+maxROI), int(yCentroid-maxROI):int(yCentroid+maxROI)]
    
    a = truncRadius

    plotExtent = [-pixelSize * (maxROI + (field.shape[0]/2 - xCentroid)), pixelSize * (maxROI + (field.shape[0]/2 - xCentroid))]
    
    # --- Extract the transverse Intensity cut --- 
    cutIntensityROI = np.abs(field[int(xCentroid-maxROI): int(xCentroid+maxROI), int(yCentroid)])**2
    norm = np.sum(cutIntensityROI)
    # --- Determine the FWHM | 1/e2 of the beam --- 
    
    
    # --- Initialising the fit functions ---
    def fitData(xSpace, yData):
        """
        Fit the erf_model to the provided data.

        Parameters:
        x_data : array-like
            Input data.
        y_data : array-like
            Output data to fit.

        Returns:
        popt : array
            Optimized parameters.
        pcov : 2D array
            Covariance of the optimized parameters.
        """
        initial_guess = [1/(2*a), 1e-4]  # Initial parameter guesses
        popt, pcov = curve_fit(FlatTop, xSpace, yData, p0=initial_guess)
        return popt, pcov
    
    def FlatTop(x, A, sigma):
        a = truncRadius
        if truncRadius == None:
            a = (11.1*1e-3)/2
        
        
        left = -a
        right = a 
        
        return A * (erf((x-left)/sigma) - erf((x-right)/sigma))
    
    
    # --- Fitting the data to the trunc-Gaussian Model ---
    if fitCut == True:
        # Creating x values
        truncROI = int(truncRadius / pixelSize)
        xSpaceTrunc = np.linspace(-truncRadius, truncRadius, int(2*truncROI+1))
        
        xPlot = np.linspace(plotExtent[0], plotExtent[1], len(cutIntensityROI))
        cutFlatTopROIFit = np.abs(field[int(xCentroid-truncROI):int(xCentroid+truncROI+1), int(yCentroid)])**2
        #Changing the normalization to match the fit
        norm = np.sum(cutFlatTopROIFit)
        cutFlatTopROINormFit = cutFlatTopROIFit / norm

        # Creating a truncGaussian Fit
        popt, pcov = fitData(xPlot, cutIntensityROI)
        
        model = FlatTop(xPlot, *popt)
        print(popt, pcov)

        #print(f'Uncertainty = {np.sqrt(pcov[0][0])}')
        print(f'A = {popt[0]} ± {np.sqrt(pcov[0][0])}')
        
        
    
    # --- Plotting ---
    # Extracting the necessary parameters

    plotExtent = [-pixelSize * (maxROI + (field.shape[0]/2 - xCentroid)), pixelSize * (maxROI + (field.shape[0]/2 - xCentroid))]

    # Creating the figure 
    fig = plt.figure(figsize=(12, 8))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1, 0.5])
    ax1 = fig.add_subplot(gs[0,0])
    ax2 = fig.add_subplot(gs[0,1])
    ax3 = fig.add_subplot(gs[0,2])
    ax4 = fig.add_subplot(gs[1,:])
    
    # Plotting the Phase of the beam
    Phase = ax1.imshow(np.angle(fieldROI), cmap = cmo.curl,
                      extent = [plotExtent[0], plotExtent[1], plotExtent[0], plotExtent[1]])
    
    ax1.set_title("Phase")
    fig.colorbar(Phase, ax = ax1, orientation = 'horizontal')
    ax1.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    ax1.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
    ax1.set_xlabel('Beam size (m)')
    ax1.set_ylabel('Beam size (m)')
    
    # Plotting the Amplitude of the beam
    Amplitude = ax2.imshow(np.abs(fieldROI), cmap = cmo.curl
                      , extent = [plotExtent[0], plotExtent[1], plotExtent[0], plotExtent[1]])
    ax2.set_title("Amplitude")
    fig.colorbar(Amplitude, ax = ax2, orientation = 'horizontal')
    ax2.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    ax2.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
    ax2.set_xlabel('Beam size (m)')
    
    # Plotting the Intensity of the beam
    Intensity = ax3.imshow(np.abs(fieldROI)**2, cmap = stanford_colormap,
                           extent = [plotExtent[0], plotExtent[1], plotExtent[0], plotExtent[1]])
    ax3.set_title("Intensity")
    fig.colorbar(Intensity, ax = ax3, orientation = 'horizontal')
    ax3.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    ax3.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
    ax3.set_xlabel('Beam size (m)')
    
    # Plotting the Cut Intensity Profile of the beam
    xPlot = np.linspace(plotExtent[0], plotExtent[1], len(cutIntensityROI))
    cutIntensityROINorm = cutIntensityROI/norm
    ax4.plot(xPlot, cutIntensityROINorm)
    #ax4.plot(xSpaceTrunc, cutIntensityROINormFit) #Changed briefly for testing

    # Formatting the axes
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((-4, 4))
    ax4.xaxis.set_major_formatter(formatter)
    ax4.yaxis.set_major_formatter(formatter)
    ax4.set_title("Center cut of the Intensity of the propagated beam")
    ax4.set_xlabel('Beam size (m)')
    ax4.set_ylabel('Normalized Intensity')
    
    if fitCut == True:
        # Overlaying the cut-Gaussian fit 
        ax4.plot(xPlot, model/np.sum(model), 'r--')
        
        edge = int(model.shape[0]/2 - truncRadius/pixelSize+2)
        #ax4.plot(-truncRadius + 2*pixelSize, model[edge]/np.sum(model), 'ko')
        # Adding a text box giving the cutPercentage for the truncGaussian Fit ---
        cutString = f'Flatness = {model[edge]/model[int(model.shape[0]/2)]*100:.2f}%'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax4.text(0.8, 0.9, cutString, transform=ax4.transAxes, fontsize=14,
                verticalalignment='top', bbox=props)
        
        
    # --- Extra decoration ---
    # Plotting the expected truncation radius
    if truncRadius != None:
        ax4.axvline(-truncRadius,linestyle = '--', color = 'k', alpha = 0.5)
        ax4.axvline(truncRadius,linestyle = '--', color = 'k', alpha = 0.5)
    
    # Adding a title
    fig.suptitle(title, size = 20)
    
    # Extra Arrangements
    fig.tight_layout()
    plt.plot()
    return


def superTruncGaussian(inputBeam, targetRadius =(1.2e-3)/2, n = 1, trunc = 50,
                       extent = [-1.27 * 1e-2, 1.27 * 1e-2], plot = False):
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
    plot : Bool, optional
        Decides if outputs should be plotted. The default is False.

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
    sigma = targetRadius / (2*np.sqrt(2*np.log(100/trunc))) * 2 * np.sqrt(2)
    intensity = np.abs(np.exp(-(rSquare/ (2*sigma**2))**n)) **2
    if trunc != None: 
        intensity[intensity < trunc * np.max(intensity) / 100] = 0
        area = np.sum((intensity>0)) # (intensity>1e-5)
        radius = np.sqrt(area / np.pi) * (2*extent[1]/intensity.shape[1])
        print('Target Diameter:', 2 * radius * 1e3 , 'mm')
    
    if plot:
        plt.imshow(intensity, extent = [extent[0], extent[1], extent[0], extent[1]], cmap = cmo.curl)
        #plt.title("Cut-Guassian Target")
        plt.xlabel('Distance (m)', size = 13)
        plt.ylabel('Distance (m)', size = 13)
        plt.tight_layout()
        plt.colorbar()
        plt.show()
        
    return intensity


def autocorrelation_2d_fft(image, pad=True):
    """FFT-based autocorrelation with optional padding.
    
    Parameters:
    image : ndarray
        2D input image.
    pad : bool, optional
        If True, pad image to compute linear autocorrelation. If False, use circular correlation.
    
    Returns:
    autocorr : ndarray
        Normalized 2D autocorrelation.
    """
    image = image.astype(float)
    image -= np.mean(image)  # Subtract mean to remove DC component
    
    if pad:
        # Pad to (2N-1) x (2M-1) to avoid wrap-around
        N, M = image.shape
        padded_shape = (2 * N - 1, 2 * M - 1)
        padded_image = np.zeros(padded_shape)
        padded_image[:N, :M] = image
    else:
        padded_image = image
    
    # Compute 2D FFT
    fft_image = fft2(padded_image)
    
    # Power spectrum (conjugate multiplication)
    power_spectrum = fft_image * np.conj(fft_image)
    
    # Inverse FFT to get autocorrelation
    autocorr = fftshift(np.real(ifft2(power_spectrum)))
    
    # Normalize autocorrelation
    autocorr /= np.max(autocorr)

    if pad:
        start_x, start_y = (padded_shape[0] - N) // 2, (padded_shape[1] - M) // 2
        autocorr = autocorr[start_x:start_x + N, start_y:start_y + M]
    
    return autocorr

def estimate_speckle_size(autocorr, pixel_size=1.0):
    # Get the center of the autocorrelation (image center)
    # Written with AI. To Grok is to understand.
    ny, nx = autocorr.shape
    center_y, center_x = ny // 2, nx // 2
    
    # Extract radial profile from center
    x = np.arange(nx) - center_x
    y = np.arange(ny) - center_y
    xx, yy = np.meshgrid(x, y)
    r = np.sqrt(xx**2 + yy**2)
    
    # Find the radius where autocorrelation drops to 1/e
    radial_profile = []
    r_values = np.unique(np.round(r).astype(int))
    for radius in r_values:
        mask = (np.round(r).astype(int) == radius)
        if np.sum(mask) > 0:
            radial_profile.append(np.mean(autocorr[mask]))
    
    radial_profile = np.array(radial_profile)
    
    # Find speckle size (FWHM of autocorrelation)
    threshold = 1 / np.e
    idx = np.where(radial_profile <= threshold)[0]
    if len(idx) > 0:
        speckle_radius = r_values[idx[0]] * pixel_size
    else:
        speckle_radius = np.nan
    
    return speckle_radius, r_values * pixel_size, radial_profile


def AutoCorr(field, extent = [-1.27e-2, 1.27e-2], title = "Characteristic Speckle Analysis",
             truncRadius = 6e-4, clip = 0.7):
    pixelSize = 2*extent[1] / field.shape[0]
    intensity = np.abs(field)**2
    # ––– Do an Autocorrelation of each image ––––––––––––––
    # Need to reduce the ROI to only within the beam (no outside) <1/sqrt(2) to be within the beam only
    autoCorrExtent     = [int((field.shape[0]/2 - clip*truncRadius/pixelSize)),
                          int((field.shape[0]/2 + clip*truncRadius/pixelSize))] 
    
    autoCorrData   = intensity[autoCorrExtent[0] : autoCorrExtent[1],
                               autoCorrExtent[0] : autoCorrExtent[1]]
    autoCorrData   = autoCorrData # the outputFP is an intensity for now 
    autoCorrData  /= np.sum(autoCorrData)

    # Perform the autocorrelation
    autocorr = autocorrelation_2d_fft(autoCorrData, pad = True)
    # Extract stats 
    speckle_radius, r_values, radial_profile = estimate_speckle_size(autocorr, pixel_size = pixelSize)
    
    # ––– Plotting the results –––––––––––––––––––––––––––––
    
    fig = plt.figure(figsize=(12, 5))
    gs = gridspec.GridSpec(1, 3)
    ax1 = fig.add_subplot(gs[0,0])
    ax2 = fig.add_subplot(gs[0,1])
    ax3 = fig.add_subplot(gs[0,2])
    
    # ––– Plotting the Intensity pattern –––––––––––––––––––
    ax1.set_title("Speckle Pattern")
    Intensity = ax1.imshow(autoCorrData,
               cmap = StanfordColormap(),
               extent = [autoCorrExtent[0]*pixelSize*1e3, autoCorrExtent[1]*pixelSize*1e3,
                         autoCorrExtent[0]*pixelSize*1e3, autoCorrExtent[1]*pixelSize*1e3],
               vmin = 0)
    fig.colorbar(Intensity, ax = ax1, orientation = 'horizontal')
    ax1.set_xlabel("Distance (mm)")
    ax1.set_ylabel("Distance (mm)")
    
    # ––– Plotting the autocorrelation ––––––––––––––––––––
    ax2.set_title("Autocorrelation")
    Autocorrelation = ax2.imshow(autocorr, cmap = cmo.haline, norm = LogNorm())
    fig.colorbar(Autocorrelation, ax = ax2, orientation = 'horizontal')
    ax2.set_xlabel("Distance (pixels)")
    ax2.set_ylabel("Distance (pixels)")
    
    # ––– Plotting the radial autocorrelation –––––––––––––
    ax3.set_title("Radial cut of AutoCorrelation")
    ax3.plot(r_values*1e6, radial_profile)
    ax3.hlines(y=np.max(radial_profile)/2, xmin = r_values[0], xmax = r_values[-1],
               color = 'r', linestyle = '--',
               label = f"Speckle radius {speckle_radius*1e6:.2f} um")
    ax3.set_xlabel("Distance (um)")
    ax3.set_ylabel("Intensity")
    ax3.legend()
    
    # ––– Extra Plotting Decoration –––
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()
    
    return speckle_radius, autocorr, r_values, radial_profile



if __name__ == "__main__":
    
    
    # --- Testing the Truncated Gaussian Fit --- 
    testArray = np.ones([2**12+1, 2**12+1])
    extent = [-1.27e-2, 1.27e-2]
    
    targetRadius = (1.2/2)*1e-3 # Radius of the target that should be achieved after propagation
    trunc = 50
    test = superTruncGaussian(testArray, targetRadius = targetRadius, n = 1, trunc = trunc, 
                           extent = [-1.27 * 1e-2, 1.27 * 1e-2], plot = True)
    test += (np.random.rand(testArray.shape[0], testArray.shape[1]))*1e-1
    plotBeam(np.sqrt(test), title='Truncation test', fitCut = True, truncRadius= targetRadius, extent = extent)
    
    xSpace = np.linspace(-0.6e-3, 0.6e-3, num = 97)
    #modelFit = truncGaussianModel(xSpace, 0.509593e-3)

    
    '''filepath = '/Users/thomas/Desktop/SLAC 2025/Simulations/Phase Plate/IFTAPhases/SimulatedData_Facet4.h5'
    with h5py.File(filepath, 'r') as file:
        field = file['OutputBeam'][:]

    plt.imshow(np.abs(field)**2)
    plotBeam(field, title = 'Output beam', fitCut = True, truncRadius=(5.5/2 * 1e-3), extent = [-1.5*1.27 * 1e-2, 1.5*1.27 * 1e-2])'''
    
    