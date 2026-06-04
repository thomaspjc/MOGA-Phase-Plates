import os
import numpy as np

from IFTA_Core import IFTA_1, get_fftw_plans
from Objectives import (
    SSE,
    speckle_size_from_field_fast,
    phaseplate_kspace_second_moment,
    zerothOrder,
    zerothOrderTolerance,
    SSE_Profile,
)


# --- Worker-local globals ---
CTX = None
SPECKLE_CACHE = {}
SSE_CACHE = {}


def init_worker(context):
    """
    Initialize the worker-local context for Phase 1 evaluations.

    Parameters
    ----------
    context : dict
        dictionary containing the static optics arrays and run parameters

    Returns
    -------
    None
    """
    global CTX, SPECKLE_CACHE, SSE_CACHE
    CTX = context
    SPECKLE_CACHE = {}
    SSE_CACHE = {}

    print(f"[init_worker] PID={os.getpid()} starting", flush=True)

    get_fftw_plans(
        shape = CTX["propagatorForward"].shape,
        axes = (0, 1),
        dtype = CTX["dtype"],
        threads = CTX["fftw_threads"],
        flags = ("FFTW_MEASURE",),
    )

def HybridGA(x: dict) -> dict:
    global CTX, SPECKLE_CACHE, SSE_CACHE

    try:
        #randomSeed = int(x["seed"])
        focals = np.array([float(x["f0"]), float(x["f1"]), float(x["f2"])], dtype = np.float32)
        alphas = np.array(
            [x["alpha0"], x["alpha1"], x["alpha2"], x["alpha3"]], #x["alpha4"]],
            dtype=np.float32, # Should maybe have this setup throught the CTX as well
        )
        betas = np.array([x["beta0"], x["beta1"], x["beta2"]], dtype = np.float32)

        phase, field = IFTA_1(
            inputField=CTX["inputBeam"],
            target=CTX["target"],
            steps=CTX["steps"],
            z0=CTX["z0"],
            f=CTX["f"],
            z=CTX["z"],
            iteration=CTX["iteration"],
            nProp=CTX["nProp"],
            nLens=CTX["nLens"],
            extent=CTX["extent"],
            size=CTX["size"],
            wavelength=CTX["wavelength"],
            seeds = CTX["seeds"],
            focals = focals,
            alphas=alphas,
            betas=betas,
            propagatorForward=CTX["propagatorForward"],
            propagatorBackward=CTX["propagatorBackward"],
            propagatorForward0=CTX["propagatorForward0"],
            propagatorBackward0=CTX["propagatorBackward0"],
            lensShiftForward=CTX["lensShiftForward"],
            lensShiftBackward=CTX["lensShiftBackward"],
            mask=CTX["mask_size"],
            fftw_threads=CTX["fftw_threads"],
            dtype = CTX["dtype"],
        )

        intensity = np.abs(field) ** 2

        SSE_metric = SSE(CTX["target"], intensity)

        
        speckle_radius_m, _, _, _ = speckle_size_from_field_fast(
            field=field,
            extent=CTX["extent"],
            truncRadius=CTX["truncRadius"],
            clip=CTX["clip"],
            threshold_mode="1/e",
            pad=True,
            use_next_fast_len=True,
            subtract_mean=True,
            normalize_ac=True,
            return_autocorr=False,
            cache=SPECKLE_CACHE,
        )


        
        k_rms = phaseplate_kspace_second_moment(
            phase,
            extent=CTX["extent"],
            use_phasor=True,
            remove_dc=True,
        )

        zerothOrderIntensity = zerothOrder(phase, CTX["inputBeam"])

        sseProfile = SSE_Profile(CTX["target"],
                                intensity,
                                targetRadius=CTX["truncRadius"],
                                extent=CTX["extent"],
                                cache=SSE_CACHE,
                                )

        """
        toleranceIntensity = zerothOrderTolerance(
            phase,
            CTX["inputBeam"],
            tolerance=CTX["tolerance"],
        )"""

        return {
            "SSE": float(SSE_metric),
            "speckle": float(speckle_radius_m),
            "k_rms": float(k_rms),
            "zerothOrder": float(zerothOrderIntensity),
            "SSE_Profile": float(sseProfile),
            #"zerothTolerance": float(toleranceIntensity),
        }

    except Exception as exc:
        print(f"[PID {os.getpid()}] HybridGA failed: {exc}")
        return {
            "SSE": np.inf,
            "speckle": np.inf,
            "k_rms": np.inf,
            "zerothOrder": np.inf,
            "SSE_Profile": np.inf,
            #"zerothTolerance": np.inf,
        }