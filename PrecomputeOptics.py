import numpy as np
from Optics import Gaussian, MaskOptics
from Optics import InitializePropagator, InitializeLens
import h5py
from scipy.fft import ifftshift

def PrecomputeOpticsContext(
    w0,
    extent,
    wavelength,
    maskSize,
    z,
    z0,
    f,
    size,
    nProp,
    nLens,
    target,
    initializationWorkers=1,
    sizeFactor=10,
    dtype = np.dtype('complex64')
):
    """
    Precompute the static optics objects needed by the IFTA / GA pipeline.

    Parameters
    ----------
    w0 : float
        waist of the input Gaussian beam
    extent : list
        spatial extent of the beam array in meters
    wavelength : float
        wavelength of the beam in meters
    maskSize : float
        radius of the input aperture mask in meters
    z : float
        propagation distance from lens to Fourier plane
    z0 : float or None
        propagation distance before the lens; if None, this stage is skipped
    f : float
        focal length of the lens
    size : int
        padding factor for fast FFT propagation
    nProp : float
        refractive index of the propagation medium
    nLens : float
        refractive index of the lens medium
    target : np.array
        intensity profile of the target in the Fourier plane
    initializationWorkers : int, optional
        number of workers to use during propagator initialization
    sizeFactor : int, optional
        power defining the beam grid size

    Returns
    -------
    context : dict
        dictionary containing the precomputed optics arrays and metadata
    """
    # ——— Setting the data type ———
    dtype = np.dtype(dtype)
    
    # ——— Creating the Input Beam ———
    inputBeam = Gaussian(
        sizeFactor=sizeFactor,
        plot=False,
        w0=w0,
        extent=extent,
        wavelength=wavelength,
        dtype = dtype
    )
    inputBeam = MaskOptics(inputBeam, maskSize, extent=extent, dtype = dtype)

    # ——— Create the Propagator/Lens Matrices ———
    propagatorForward = ifftshift(
        InitializePropagator(
            inputBeam,
            z,
            padding=size,
            nProp=nProp,
            extent=extent,
            wavelength=wavelength,
            workers=initializationWorkers,
            dtype = dtype
        )
    )

    propagatorBackward = ifftshift(
        InitializePropagator(
            inputBeam,
            -z,
            padding=size,
            nProp=nProp,
            extent=extent,
            wavelength=wavelength,
            workers=initializationWorkers,
            dtype = dtype
        )
    )

    if z0 is not None:
        propagatorForward0 = ifftshift(
            InitializePropagator(
                inputBeam,
                z0,
                padding=size,
                nProp=nLens,
                extent=extent,
                wavelength=wavelength,
                workers=initializationWorkers,
                dtype = dtype
            )
        )

        propagatorBackward0 = ifftshift(
            InitializePropagator(
                inputBeam,
                -z0,
                padding=size,
                nProp=nLens,
                extent=extent,
                wavelength=wavelength,
                workers=initializationWorkers,
                dtype = dtype
            )
        )
    else:
        propagatorForward0 = None
        propagatorBackward0 = None

    lensShiftForward = InitializeLens(
        inputBeam,
        f,
        nLens=nLens,
        nProp=nProp,
        extent=extent,
        wavelength=wavelength,
        dtype = dtype
    )

    lensShiftBackward = InitializeLens(
        inputBeam,
        -f,
        nLens=nLens,
        nProp=nProp,
        extent=extent,
        wavelength=wavelength,
        dtype = dtype
    )

    context = {
        "inputBeam": inputBeam,
        "propagatorForward": propagatorForward,
        "propagatorBackward": propagatorBackward,
        "propagatorForward0": propagatorForward0,
        "propagatorBackward0": propagatorBackward0,
        "lensShiftForward": lensShiftForward,
        "lensShiftBackward": lensShiftBackward,
        "target": target,
        "meta": {
            "w0": w0,
            "extent": extent,
            "wavelength": wavelength,
            "maskSize": maskSize,
            "z": z,
            "z0": z0,
            "f": f,
            "size": size,
            "nProp": nProp,
            "nLens": nLens,
            "sizeFactor": sizeFactor,
            "dtype": np.dtype(dtype).name,
        },
    }

    return context


def LoadPrecomputedContext(filepath):
    """
    Load a precomputed optics context saved in an H5 file.

    Parameters
    ----------
    filepath : str
        path to the saved H5 file

    Returns
    -------
    context : dict
        dictionary containing the precomputed optics arrays and metadata
    """

    context = {}

    with h5py.File(filepath, "r") as file:
        context["inputBeam"] = np.array(file["inputBeam"], dtype = 'complex64')
        context["propagatorForward"] = np.array(file["propagatorForward"], dtype = 'complex64')
        context["propagatorBackward"] = np.array(file["propagatorBackward"], dtype = 'complex64')
        context["target"] = np.array(file["target"])

        if "propagatorForward0" in file:
            context["propagatorForward0"] = np.array(file["propagatorForward0"], dtype = 'complex64')
        else:
            context["propagatorForward0"] = None

        if "propagatorBackward0" in file:
            context["propagatorBackward0"] = np.array(file["propagatorBackward0"], dtype = 'complex64')
        else:
            context["propagatorBackward0"] = None

        context["lensShiftForward"] = np.array(file["lensShiftForward"], dtype = 'complex64')
        context["lensShiftBackward"] = np.array(file["lensShiftBackward"], dtype = 'complex64')

        meta = {}
        if "meta" in file:
            for key, value in file["meta"].attrs.items():
                meta[key] = value
        context["meta"] = meta

    return context


def SavePrecomputedContext(context, filepath):
    with h5py.File(filepath, "w") as file:
        file.create_dataset("inputBeam", data=context["inputBeam"])
        file.create_dataset("propagatorForward", data=context["propagatorForward"])
        file.create_dataset("propagatorBackward", data=context["propagatorBackward"])
        file.create_dataset("target", data=context["target"])

        if context["propagatorForward0"] is not None:
            file.create_dataset("propagatorForward0", data=context["propagatorForward0"])

        if context["propagatorBackward0"] is not None:
            file.create_dataset("propagatorBackward0", data=context["propagatorBackward0"])

        file.create_dataset("lensShiftForward", data=context["lensShiftForward"])
        file.create_dataset("lensShiftBackward", data=context["lensShiftBackward"])

        meta_group = file.create_group("meta")
        for key, value in context["meta"].items():
            meta_group.attrs[key] = value
    return


