import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from IFTA_Core import IFTA_1, get_fftw_plans


# --- Worker-local global context ---
RECOMPUTE_CTX = None


def BuildWorkerContextPhase1Recompute(
    optics_context,
    seeds,
    *,
    n_iterations,
    steps,
    fftw_threads=1,
    fftw_flags=("FFTW_MEASURE",),
    dtype = np.dtype('complex64').name
):
    """
    Build the worker context dictionary used by the Phase-2 phase recomputation.

    Parameters
    ----------
    optics_context : dict
        dictionary loaded from the precomputed optics file
    n_iterations : int
        number of IFTA iterations to use for recomputation
    steps : int or None
        number of discrete phase levels used for boxing
    fftw_threads : int
        number of FFTW threads per worker
    fftw_flags : tuple
        FFTW planner flags

    Returns
    -------
    context : dict
        worker context dictionary
    """
    context = {}

    # --- Precomputed optics arrays ---
    context.update(optics_context)

    # --- Promote metadata if present ---
    meta = optics_context.get("meta", {})
    for key, value in meta.items():
        context[key] = value

    # --- Normalize naming conventions ---
    if "mask_size" not in context and "maskSize" in context:
        context["mask_size"] = context["maskSize"]

    # --- Recompute settings ---
    context["iteration"] = int(n_iterations)
    context["steps"] = steps
    context["fftw_threads"] = int(fftw_threads)
    context["fftw_flags"] = tuple(fftw_flags)
    context['dtype'] = np.dtype(dtype).name
    context['seeds'] = np.array(seeds)

    # --- Type cleanup where useful ---
    if "extent" in context:
        context["extent"] = list(context["extent"])

    if "size" in context:
        context["size"] = int(context["size"])

    if "sizeFactor" in context:
        context["sizeFactor"] = int(context["sizeFactor"])

    # --- Required-key validation ---
    required_keys = [
        "inputBeam",
        "target",
        "propagatorForward",
        "propagatorBackward",
        "lensShiftForward",
        "lensShiftBackward",
        "wavelength",
        "extent",
        "mask_size",
        "z",
        "z0",
        "f",
        "nProp",
        "nLens",
        "size",
        "seeds",
    ]

    for key in required_keys:
        if key not in context:
            raise KeyError(f"Missing required context key: {key}")

    return context


def init_recompute_worker(context):
    """
    Initialize the worker-local context for Phase-2 recomputation.

    Parameters
    ----------
    context : dict
        worker context dictionary

    Returns
    -------
    None
    """
    global RECOMPUTE_CTX
    RECOMPUTE_CTX = context

    # Prewarm FFTW plans once per worker
    get_fftw_plans(
        shape=RECOMPUTE_CTX["propagatorForward"].shape,
        axes=(0, 1),
        dtype = RECOMPUTE_CTX["dtype"],
        threads=RECOMPUTE_CTX["fftw_threads"],
        flags=tuple(RECOMPUTE_CTX["fftw_flags"]),
    )


def recompute_candidate_phase(candidate):
    """
    Recompute the final phase for one selected candidate by rerunning IFTA.

    Parameters
    ----------
    candidate : dict
        candidate dictionary containing:
        - seed
        - f0
        - alpha0 ... alpha4

    Returns
    -------
    result : dict
        dictionary containing the candidate parameters and recomputed final phase
    """
    global RECOMPUTE_CTX

    if RECOMPUTE_CTX is None:
        raise RuntimeError("Worker context was not initialized.")

    
    focals = np.array([float(candidate["f0"]), float(candidate["f1"]), float(candidate["f2"])], dtype = np.float32)
    alphas = np.array(
        [candidate["alpha0"], candidate["alpha1"], candidate["alpha2"], candidate["alpha3"]], #x["alpha4"]],
        dtype=np.float32, # Should maybe have this setup throught the CTX as well
    )
    betas = np.array([candidate["beta0"], candidate["beta1"], candidate["beta2"]], dtype = np.float32)

    phase, field = IFTA_1(
        inputField=RECOMPUTE_CTX["inputBeam"],
        target=RECOMPUTE_CTX["target"],
        steps=RECOMPUTE_CTX["steps"],
        z0=RECOMPUTE_CTX["z0"],
        f=RECOMPUTE_CTX["f"],
        z=RECOMPUTE_CTX["z"],
        iteration=RECOMPUTE_CTX["iteration"],
        nProp=RECOMPUTE_CTX["nProp"],
        nLens=RECOMPUTE_CTX["nLens"],
        extent=RECOMPUTE_CTX["extent"],
        size=RECOMPUTE_CTX["size"],
        wavelength=RECOMPUTE_CTX["wavelength"],
        seeds = RECOMPUTE_CTX["seeds"],
        focals = focals,
        alphas=alphas,
        betas=betas,
        propagatorForward=RECOMPUTE_CTX["propagatorForward"],
        propagatorBackward=RECOMPUTE_CTX["propagatorBackward"],
        propagatorForward0=RECOMPUTE_CTX["propagatorForward0"],
        propagatorBackward0=RECOMPUTE_CTX["propagatorBackward0"],
        lensShiftForward=RECOMPUTE_CTX["lensShiftForward"],
        lensShiftBackward=RECOMPUTE_CTX["lensShiftBackward"],
        mask=RECOMPUTE_CTX["mask_size"],
        fftw_threads=RECOMPUTE_CTX["fftw_threads"],
        dtype=RECOMPUTE_CTX["dtype"],
    )

    return {
        "seeds": RECOMPUTE_CTX["seeds"],
        "alpha0": float(alphas[0]),
        "alpha1": float(alphas[1]),
        "alpha2": float(alphas[2]),
        "alpha3": float(alphas[3]),
        "beta0": float(betas[0]),
        "beta1": float(betas[1]),
        "beta2": float(betas[2]),
        "f0": float(focals[0]),
        "f1": float(focals[1]),
        "f2": float(focals[2]),
        "phase": phase,
        #"field": field,
    }


def recompute_selected_phases_parallel(
    df_selected,
    optics_context,
    *,
    n_iterations,
    steps,
    seeds,
    fftw_threads=1,
    fftw_flags=("FFTW_MEASURE",),
    max_workers=16,
    dtype = np.dtype("complex64").name
):
    """
    Recompute final phases for selected Phase-1 candidates in parallel.

    Parameters
    ----------
    df_selected : pandas.DataFrame
        dataframe containing selected Phase-1 candidates
    optics_context : dict
        dictionary loaded from LoadPrecomputedContext(...)
    n_iterations : int
        number of IFTA iterations used for the rerun
    steps : int or None
        number of discrete phase levels used in the IFTA
    fftw_threads : int
        number of FFTW threads per worker
    fftw_flags : tuple
        FFTW planner flags
    max_workers : int or None
        number of worker processes to use

    Returns
    -------
    results : list[dict]
        list of dictionaries containing the candidate parameters and recomputed phases
    """
    context = BuildWorkerContextPhase1Recompute(
        optics_context,
        seeds,
        n_iterations=n_iterations,
        steps=steps,
        fftw_threads=fftw_threads,
        fftw_flags=fftw_flags,
        dtype = np.dtype(dtype).name,
    )

    candidate_cols = ["alpha0", "alpha1", "alpha2", "alpha3",
                      "beta0", "beta1", "beta2",
                      "f0", "f1", "f2",
                     ] 
    candidates = df_selected[candidate_cols].to_dict(orient="records")

    max_workers = min(max_workers, len(candidates))

    mp_ctx = mp.get_context("spawn")

    with ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=mp_ctx,
        initializer=init_recompute_worker,
        initargs=(context,),
    ) as executor:
        results = list(executor.map(recompute_candidate_phase, candidates))

    return results