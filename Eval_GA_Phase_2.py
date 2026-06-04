import os
import numpy as np

from Objectives import (
    SSE,
    speckle_size_from_field_fast,
    phaseplate_kspace_second_moment,
    zerothOrder,
    zerothOrderTolerance,
)
from IFTA_Core import IFTA_2, get_fftw_plans
from Writers import LoadSingleArchivePhase


# --- Worker-local globals ---
CTX = None
SPECKLE_CACHE = {}
PHASE_FILE_CACHE = {}


def init_worker_phase2(context):
    """
    Initialize the worker-local context for Phase 2 evaluations.
    """
    global CTX, SPECKLE_CACHE, PHASE_FILE_CACHE
    CTX = context
    SPECKLE_CACHE = {}
    PHASE_FILE_CACHE = {}

    get_fftw_plans(
        shape=CTX["propagatorForward"].shape,
        axes=(0, 1),
        dtype="complex128",
        threads=CTX["fftw_threads"],
        flags=tuple(CTX["fftw_flags"]),
    )


def Perturbation(phase, seed, amplitude, wrap_mode="pm_pi"):
    """
    Apply a random perturbation to a phase mask.
    """
    rng = np.random.default_rng(int(seed))
    perturbation = (2.0 * rng.random(phase.shape) - 1.0) * float(amplitude)

    phasePerturbed = phase + perturbation
    """
    if wrap_mode == "pm_pi":
        phasePerturbed = (phasePerturbed + np.pi) % (2 * np.pi) - np.pi
    elif wrap_mode == "0_2pi":
        phasePerturbed = np.mod(phasePerturbed, 2 * np.pi)
    """
    return phasePerturbed


def _load_phase_cached(phase_file):
    """
    Load one archive phase file with a small worker-local cache.
    """
    global PHASE_FILE_CACHE

    if phase_file not in PHASE_FILE_CACHE:
        PHASE_FILE_CACHE[phase_file] = LoadSingleArchivePhase(phase_file)

    return PHASE_FILE_CACHE[phase_file]


def HybridGA_Phase2(x: dict) -> dict:
    """
    Evaluate one candidate solution for the Phase-2 perturbed GA-IFTA pipeline.
    """
    global CTX, SPECKLE_CACHE

    try:
        # --- Decision variables ---
        randomSeed = int(x["seed"])
        amplitude = float(x["amplitude"])
        randomPhaseSeed = int(x["phaseSeed"])

        # --- Choose archived base phase using phaseSeed ---
        rng = np.random.default_rng(randomPhaseSeed)

        if CTX["sampling_mode"] == "weighted":
            k = rng.choice(len(CTX["archive_weights"]), p=CTX["archive_weights"])
        else:
            k = rng.integers(0, len(CTX["archive_phase_files"]))

        phase_file = CTX["archive_phase_files"][k]
        base_phase = _load_phase_cached(phase_file)

        # --- Perturb archived phase ---
        inputPhasePerturbed = Perturbation(
            base_phase,
            seed=randomPhaseSeed,
            amplitude=amplitude,
            wrap_mode=CTX["perturb_wrap"],
        )

        # --- Run Phase-2 IFTA refinement ---
        phase, field = IFTA_2(
            inputField=CTX["inputBeam"],
            inputPhase=inputPhasePerturbed,
            target=CTX["target"],
            steps=CTX["steps"],
            z0=CTX["z0"],
            f=CTX["f"],
            z=CTX["z"],
            randomSeed=randomSeed,
            iteration=CTX["iteration"],
            nProp=CTX["nProp"],
            nLens=CTX["nLens"],
            extent=CTX["extent"],
            size=CTX["size"],
            wavelength=CTX["wavelength"],
            propagatorForward=CTX["propagatorForward"],
            propagatorBackward=CTX["propagatorBackward"],
            propagatorForward0=CTX["propagatorForward0"],
            propagatorBackward0=CTX["propagatorBackward0"],
            lensShiftForward=CTX["lensShiftForward"],
            lensShiftBackward=CTX["lensShiftBackward"],
            mask=CTX["mask_size"],
            fftw_threads=CTX["fftw_threads"],
        )

        # --- Objective 1: SSE ---
        intensity = np.abs(field) ** 2
        SSE_metric = SSE(CTX["target"], intensity)

        # --- Objective 2: Characteristic Speckle ---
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

        # --- Objective 3: k-space RMS ---
        k_rms = phaseplate_kspace_second_moment(
            phase,
            extent=CTX["extent"],
            use_phasor=True,
            remove_dc=True,
        )

        # --- Objective 4: Zeroth Order Transmission ---
        zerothOrderIntensity = zerothOrder(phase, CTX["inputBeam"])

        # --- Objective 5: Fabrication Tolerance ---
        toleranceIntensity = zerothOrderTolerance(
            phase,
            CTX["inputBeam"],
            tolerance=CTX["tolerance"],
        )

        return {
            "SSE": float(SSE_metric),
            "speckle": float(speckle_radius_m),
            "k_rms": float(k_rms),
            "zerothOrder": float(zerothOrderIntensity),
            "zerothTolerance": float(toleranceIntensity),
        }

    except Exception as exc:
        print(f"[PID {os.getpid()}] HybridGA_Phase2 failed: {exc}")
        return {
            "SSE": np.inf,
            "speckle": np.inf,
            "k_rms": np.inf,
            "zerothOrder": np.inf,
            "zerothTolerance": np.inf,
        }