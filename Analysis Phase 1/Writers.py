import os
import yaml
import h5py
import numpy as np

def WritePhase1YAML(
    yaml_path,
    *,
    run_name,
    run_dir,
    precomputed_context_h5,
    results_h5,
    checkpoint_csv,
    population_size,
    n_generations,
    deduplicate_output,
    iteration,
    steps,
    size,
    fftw_threads,
    fftw_flags,
    wavelength,
    w0,
    extent,
    mask_size,
    z,
    z0,
    f,
    nProp,
    nLens,
    truncRadius,
    clip,
    tolerance,
    variables,
    objectives,
):
    """
    Write the Phase-1 YAML configuration file for the GA / IFTA pipeline.

    Parameters
    ----------
    yaml_path : str
        path where the YAML file should be written
    run_name : str
        name of the run
    run_dir : str
        directory associated with the run
    precomputed_context_h5 : str
        path to the saved precomputed optics context
    results_h5 : str
        path to the output H5 results file
    checkpoint_csv : str
        path to the CSV checkpoint file
    population_size : int
        NSGA-II population size
    n_generations : int
        number of generations to run
    deduplicate_output : bool
        whether the generator should deduplicate candidates
    iteration : int
        number of IFTA iterations per evaluation
    steps : int or None
        number of discrete phase levels used in the IFTA
    size : int
        padding factor for the propagation
    fftw_threads : int
        number of FFTW threads per worker
    fftw_flags : list
        FFTW planner flags
    wavelength : float
        wavelength of the beam in meters
    w0 : float
        input Gaussian waist in meters
    extent : list or tuple
        spatial extent of the beam array
    mask_size : float
        aperture radius in meters
    z : float
        propagation distance after the lens
    z0 : float or None
        propagation distance before the lens
    f : float
        focal length of the lens
    nProp : float
        refractive index of the propagation medium
    nLens : float
        refractive index of the lens medium
    truncRadius : float
        truncation radius used in the speckle objective
    clip : float
        ROI clipping factor used in the speckle objective
    tolerance : float
        fabrication tolerance depth error in meters
    variables : dict
        VOCS variable bounds dictionary
    objectives : dict
        VOCS objectives dictionary

    Returns
    -------
    config : dict
        dictionary that was written to the YAML file
    """

    os.makedirs(os.path.dirname(os.path.abspath(yaml_path)), exist_ok=True)
    os.makedirs(run_dir, exist_ok=True)

    config = {
        "run": {
            "name": str(run_name),
            "run_dir": str(run_dir),
        },
        "files": {
            "precomputed_context_h5": str(precomputed_context_h5),
            "results_h5": str(results_h5),
            "checkpoint_csv": str(checkpoint_csv),
        },
        "ga": {
            "population_size": int(population_size),
            "n_generations": int(n_generations),
            "deduplicate_output": bool(deduplicate_output),
        },
        "ifta": {
            "iteration": int(iteration),
            "steps": None if steps is None else int(steps),
            "size": int(size),
            "fftw_threads": int(fftw_threads),
            "fftw_flags": ["FFTW_PATIENT"],
        },
        "beamline": {
            "wavelength": float(wavelength),
            "w0": float(w0),
            "extent": [float(extent[0]), float(extent[1])],
            "mask_size": float(mask_size),
            "z": float(z),
            "z0": None if z0 is None else float(z0),
            "f": float(f),
            "nProp": float(nProp),
            "nLens": float(nLens),
        },
        "objectives": {
            "truncRadius": float(truncRadius),
            "clip": float(clip),
            "tolerance": float(tolerance),
        },
        "vocs": {
            "variables": variables,
            "objectives": objectives,
        },
    }

    with open(yaml_path, "w") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    return config



def LoadPhase1YAML(yaml_path):
    """
    Load the Phase-1 YAML configuration file for the GA / IFTA pipeline.

    Parameters
    ----------
    yaml_path : str
        path to the YAML configuration file

    Returns
    -------
    config : dict
        dictionary containing the Phase-1 run configuration
    """

    with open(yaml_path, "r") as file:
        config = yaml.safe_load(file)

    return config


def WritePBSPhase1(
    pbs_path,
    *,
    job_name,
    account,
    queue,
    walltime,
    config_path,
    python_script="run_phase1.py",
    conda_env="xopt311",
    select=1,
    ncpus=128,
    mpiprocs=128,
    workdir="$PBS_O_WORKDIR",
    join_output=True,
):
    """
    Write the PBS submission script for the Phase-1 GA run.

    Parameters
    ----------
    pbs_path : str
        path where the PBS file should be written
    job_name : str
        name of the PBS job
    account : str
        allocation / project account name
    queue : str
        PBS queue name
    walltime : str
        requested walltime in format HH:MM:SS
    config_path : str
        path to the Phase-1 YAML configuration file
    python_script : str, optional
        path to the run_phase1.py script
    conda_env : str, optional
        name of the conda environment to activate
    select : int, optional
        number of nodes requested
    ncpus : int, optional
        number of CPUs requested per node
    mpiprocs : int, optional
        number of MPI processes requested per node
    workdir : str, optional
        working directory to enter before running the job
    join_output : bool, optional
        whether to merge stdout and stderr using #PBS -j oe

    Returns
    -------
    pbs_text : str
        full PBS script text that was written to file
    """

    os.makedirs(os.path.dirname(os.path.abspath(pbs_path)), exist_ok=True)

    lines = [
        "#!/bin/bash",
        f"#PBS -N {job_name}",
        f"#PBS -A {account}",
        f"#PBS -q {queue}",
        f"#PBS -l select={int(select)}:ncpus={int(ncpus)}:mpiprocs={int(mpiprocs)}",
        f"#PBS -l walltime={walltime}",
    ]

    if join_output:
        lines.append("#PBS -j oe")

    lines += [
        "",
        "set -euo pipefail",
        "",
        f'cd "{workdir}"',
        "",
        "source ~/.bashrc",
        f"conda activate {conda_env}",
        "",
        "export OMP_NUM_THREADS=1",
        "export MKL_NUM_THREADS=1",
        "export OPENBLAS_NUM_THREADS=1",
        "export NUMEXPR_NUM_THREADS=1",
        "",
        'echo "Running on host: $(hostname)"',
        'echo "Working directory: $(pwd)"',
        "python --version",
        "",
        f'python {python_script} --config "{config_path}"',
        "",
    ]

    pbs_text = "\n".join(lines)

    with open(pbs_path, "w") as file:
        file.write(pbs_text)

    return pbs_text


def save_ga_run_to_h5(df, filepath, variables, objectives, extras=None, metadata=None):
    """
    Save the Phase-1 GA run data to an H5 file.

    Parameters
    ----------
    df : pandas.DataFrame
        dataframe containing the optimization results
    filepath : str
        path where the H5 file should be written
    variables : list[str]
        list of variable column names to save under /vars
    objectives : list[str]
        list of objective column names to save under /objs
    extras : list[str], optional
        list of additional dataframe columns to save under /extras
    metadata : dict, optional
        dictionary of metadata to save as file attributes

    Returns
    -------
    None
    """
    if extras is None:
        extras = []
    if metadata is None:
        metadata = {}

    with h5py.File(filepath, "w") as file:
        # --- Save metadata as file attributes ---
        for key, value in metadata.items():
            file.attrs[key] = value

        # --- Save variables ---
        g_vars = file.create_group("vars")
        for var in variables:
            if var not in df.columns:
                raise KeyError(f"Variable column '{var}' not found in dataframe.")
            g_vars.create_dataset(var, data=np.asarray(df[var]))

        # --- Save objectives ---
        g_objs = file.create_group("objs")
        for obj in objectives:
            if obj not in df.columns:
                raise KeyError(f"Objective column '{obj}' not found in dataframe.")
            g_objs.create_dataset(obj, data=np.asarray(df[obj]))

        # --- Save extras if requested ---
        if len(extras) > 0:
            g_extras = file.create_group("extras")
            for extra in extras:
                if extra not in df.columns:
                    raise KeyError(f"Extra column '{extra}' not found in dataframe.")
                g_extras.create_dataset(extra, data=np.asarray(df[extra]))



def WritePhase2YAML(
    yaml_path,
    *,
    run_name,
    run_dir,
    precomputed_context_h5,
    archive_dir,
    results_h5,
    checkpoint_csv,
    population_size,
    n_generations,
    deduplicate_output,
    iteration,
    steps,
    size,
    fftw_threads,
    fftw_flags,
    wavelength,
    w0,
    extent,
    mask_size,
    z,
    z0,
    f,
    nProp,
    nLens,
    truncRadius,
    clip,
    tolerance,
    variables,
    objectives,
    sampling_mode="weighted",
    perturb_wrap="pm_pi",
):
    """
    Write the Phase-2 YAML configuration file for the perturbed GA / IFTA pipeline.

    Parameters
    ----------
    yaml_path : str
        path where the YAML file should be written
    run_name : str
        name of the run
    run_dir : str
        directory associated with the run
    precomputed_context_h5 : str
        path to the saved precomputed optics context
    archive_dir : str
        path to the Phase-2 archive directory containing:
        - archive_index.h5
        - phases/
    results_h5 : str
        path to the output H5 results file
    checkpoint_csv : str
        path to the CSV checkpoint file
    population_size : int
        NSGA-II population size
    n_generations : int
        number of generations to run
    deduplicate_output : bool
        whether the generator should deduplicate candidates
    iteration : int
        number of IFTA iterations per evaluation
    steps : int or None
        number of discrete phase levels used in the IFTA
    size : int
        padding factor for the propagation
    fftw_threads : int
        number of FFTW threads per worker
    fftw_flags : list
        FFTW planner flags
    wavelength : float
        wavelength of the beam in meters
    w0 : float
        input Gaussian waist in meters
    extent : list or tuple
        spatial extent of the beam array
    mask_size : float
        aperture radius in meters
    z : float
        propagation distance after the lens
    z0 : float or None
        propagation distance before the lens
    f : float
        focal length of the lens
    nProp : float
        refractive index of the propagation medium
    nLens : float
        refractive index of the lens medium
    truncRadius : float
        truncation radius used in the speckle objective
    clip : float
        ROI clipping factor used in the speckle objective
    tolerance : float
        fabrication tolerance depth error in meters
    variables : dict
        VOCS variable bounds dictionary for Phase 2
    objectives : dict
        VOCS objectives dictionary
    sampling_mode : str
        archive sampling mode
    perturb_wrap : str
        phase wrapping mode after perturbation

    Returns
    -------
    config : dict
        dictionary that was written to the YAML file
    """
    os.makedirs(os.path.dirname(os.path.abspath(yaml_path)), exist_ok=True)
    os.makedirs(run_dir, exist_ok=True)

    archive_index_h5 = os.path.join(archive_dir, "archive_index.h5")

    config = {
        "run": {
            "name": str(run_name),
            "run_dir": str(run_dir),
            "progress_mode": "auto",
        },
        "files": {
            "precomputed_context_h5": str(precomputed_context_h5),
            "archive_dir": str(archive_dir),
            "archive_index_h5": str(archive_index_h5),
            "results_h5": str(results_h5),
            "checkpoint_csv": str(checkpoint_csv),
        },
        "ga": {
            "population_size": int(population_size),
            "n_generations": int(n_generations),
            "deduplicate_output": bool(deduplicate_output),
        },
        "ifta": {
            "iteration": int(iteration),
            "steps": None if steps is None else int(steps),
            "size": int(size),
            "fftw_threads": int(fftw_threads),
            "fftw_flags": list(fftw_flags),
        },
        "beamline": {
            "wavelength": float(wavelength),
            "w0": float(w0),
            "extent": [float(extent[0]), float(extent[1])],
            "mask_size": float(mask_size),
            "z": float(z),
            "z0": None if z0 is None else float(z0),
            "f": float(f),
            "nProp": float(nProp),
            "nLens": float(nLens),
        },
        "phase2": {
            "sampling_mode": str(sampling_mode),
            "perturb_wrap": str(perturb_wrap),
        },
        "objectives": {
            "truncRadius": float(truncRadius),
            "clip": float(clip),
            "tolerance": float(tolerance),
        },
        "vocs": {
            "variables": variables,
            "objectives": objectives,
        },
    }

    with open(yaml_path, "w") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    return config




def SavePhase2Archive(results, archive_dir, weights=None, phase_dtype=np.float32):
    """
    Save the Phase-2 archive using one H5 file per phase mask plus a small
    archive index H5 file.

    Output structure
    ----------------
    archive_dir/
        archive_index.h5
        phases/
            phase_000000.h5
            phase_000001.h5
            ...

    The archive_index.h5 contains:
    - archive_candidates/<column>
    - archive_weights/weights
    - archive_phase_files/files

    Each individual phase file contains:
    - phase

    Parameters
    ----------
    results : list[dict]
        list of recomputed candidate dictionaries, each containing at least:
        - seed
        - f0
        - alpha0
        - alpha1
        - alpha2
        - alpha3
        - alpha4
        - phase
    archive_dir : str
        directory where the archive should be written
    weights : array or None
        optional sampling weights for the archive candidates;
        if None, uniform weights are used
    phase_dtype : numpy dtype, optional
        dtype used to save each phase mask

    Returns
    -------
    archive_index_path : str
        path to the saved archive index H5 file
    """
    if len(results) == 0:
        raise ValueError("results is empty; nothing to save.")

    #required_keys = ["seed", "f0", "alpha0", "alpha1", "alpha2", "alpha3", "phase"]
    required_keys = ["seeds",
                     "alpha0", "alpha1", "alpha2", "alpha3",
                     "beta0", "beta1", "beta2",
                     "f0", "f1", "f2",
                     "phase",
                     ] 
    for i, result in enumerate(results):
        for key in required_keys:
            if key not in result:
                raise KeyError(f"Missing required key '{key}' in results[{i}]")

    os.makedirs(archive_dir, exist_ok=True)
    phase_dir = os.path.join(archive_dir, "phases")
    os.makedirs(phase_dir, exist_ok=True)

    n_candidates = len(results)

    # --- Candidate columns ---
    candidate_keys = ["seeds",
                      "alpha0", "alpha1", "alpha2", "alpha3",
                      "beta0", "beta1", "beta2",
                      "f0", "f1", "f2",
                     ] 
    candidate_data = {}
    for key in candidate_keys:
        values = [result[key] for result in results]
        candidate_data[key] = np.asarray(values, dtype=np.float64)

    # --- Weights ---
    if weights is None:
        archive_weights = np.ones(n_candidates, dtype=np.float64) / n_candidates
    else:
        archive_weights = np.asarray(weights, dtype=np.float64)
        if archive_weights.shape != (n_candidates,):
            raise ValueError(
                f"weights must have shape ({n_candidates},), got {archive_weights.shape}"
            )
        total = np.sum(archive_weights)
        if total <= 0:
            raise ValueError("weights must sum to a positive value")
        archive_weights = archive_weights / total

    # --- Save individual phase files ---
    phase_files = []
    for i, result in enumerate(results):
        phase_filename = f"phase_{i:06d}.h5"
        phase_relpath = os.path.join("phases", phase_filename)
        phase_abspath = os.path.join(archive_dir, phase_relpath)

        phase_array = np.asarray(result["phase"], dtype=phase_dtype)

        with h5py.File(phase_abspath, "w") as phase_file:
            phase_file.create_dataset(
                "phase",
                data=phase_array,
                compression="gzip",
                compression_opts=4,
            )

        phase_files.append(phase_relpath)

    # --- Save archive index ---
    archive_index_path = os.path.join(archive_dir, "archive_index.h5")
    with h5py.File(archive_index_path, "w") as file:
        g_candidates = file.create_group("archive_candidates")
        for key, values in candidate_data.items():
            g_candidates.create_dataset(key, data=values)

        g_weights = file.create_group("archive_weights")
        g_weights.create_dataset("weights", data=archive_weights)

        g_phase_files = file.create_group("archive_phase_files")
        dt = h5py.string_dtype(encoding="utf-8")
        g_phase_files.create_dataset("files", data=np.asarray(phase_files, dtype=dt), dtype=dt)

        meta = file.create_group("meta")
        meta.attrs["n_candidates"] = int(n_candidates)
        meta.attrs["phase_dtype"] = str(np.dtype(phase_dtype))

    return archive_index_path





def LoadPhase2ArchiveIndex(archive_index_h5):
    """
    Load the Phase-2 archive index H5 file.

    Expected structure
    ------------------
    archive_candidates/<column>
    archive_weights/weights
    archive_phase_files/files

    Parameters
    ----------
    archive_index_h5 : str
        path to the archive index H5 file

    Returns
    -------
    archive_data : dict
        dictionary containing:
        - archive_candidates : list[dict]
        - archive_weights : np.ndarray
        - archive_phase_files : list[str]
    """
    archive_dir = os.path.dirname(os.path.abspath(archive_index_h5))

    with h5py.File(archive_index_h5, "r") as file:
        if "archive_candidates" not in file:
            raise KeyError("Missing group 'archive_candidates' in archive index H5.")
        if "archive_weights" not in file:
            raise KeyError("Missing group 'archive_weights' in archive index H5.")
        if "archive_phase_files" not in file:
            raise KeyError("Missing group 'archive_phase_files' in archive index H5.")

        cand_group = file["archive_candidates"]
        cand_columns = list(cand_group.keys())
        cand_arrays = {key: np.asarray(cand_group[key]) for key in cand_columns}

        n_rows = len(next(iter(cand_arrays.values())))
        archive_candidates = []
        for i in range(n_rows):
            cand = {}
            for key, arr in cand_arrays.items():
                value = arr[i]
                if np.issubdtype(arr.dtype, np.integer):
                    cand[key] = int(value)
                elif np.issubdtype(arr.dtype, np.floating):
                    cand[key] = float(value)
                else:
                    cand[key] = value
            archive_candidates.append(cand)

        archive_weights = np.asarray(file["archive_weights"]["weights"], dtype=np.float64)
        archive_weights = archive_weights / np.sum(archive_weights)

        raw_files = np.asarray(file["archive_phase_files"]["files"])
        archive_phase_files = []
        for value in raw_files:
            if isinstance(value, bytes):
                relpath = value.decode("utf-8")
            else:
                relpath = str(value)
            archive_phase_files.append(os.path.join(archive_dir, relpath))

    if len(archive_candidates) != len(archive_weights):
        raise ValueError("archive_candidates and archive_weights have inconsistent lengths.")
    if len(archive_candidates) != len(archive_phase_files):
        raise ValueError("archive_candidates and archive_phase_files have inconsistent lengths.")

    return {
        "archive_candidates": archive_candidates,
        "archive_weights": archive_weights,
        "archive_phase_files": archive_phase_files,
    }


def LoadSingleArchivePhase(phase_h5, dtype=np.float64):
    """
    Load one phase mask from one archive phase file.
    """
    with h5py.File(phase_h5, "r") as file:
        phase = np.asarray(file["phase"], dtype=dtype)
    return phase


import os
import h5py
import numpy as np


def LoadPhase1ArchiveIndex(archive_index_h5):
    """
    Load the Phase-2 archive index H5 file.

    Expected structure
    ------------------
    archive_candidates/<column>
    archive_weights/weights
    archive_phase_files/files

    Returns
    -------
    archive_data : dict
        dictionary containing:
        - archive_candidates : list[dict]
        - archive_weights : np.ndarray
        - archive_phase_files : list[str]
    """
    archive_dir = os.path.dirname(os.path.abspath(archive_index_h5))

    with h5py.File(archive_index_h5, "r") as file:
        if "archive_candidates" not in file:
            raise KeyError("Missing group 'archive_candidates' in archive index H5.")
        if "archive_weights" not in file:
            raise KeyError("Missing group 'archive_weights' in archive index H5.")
        if "archive_phase_files" not in file:
            raise KeyError("Missing group 'archive_phase_files' in archive index H5.")

        cand_group = file["archive_candidates"]
        cand_columns = list(cand_group.keys())
        cand_arrays = {key: np.asarray(cand_group[key]) for key in cand_columns}

        n_rows = len(next(iter(cand_arrays.values())))
        archive_candidates = []

        for i in range(n_rows):
            cand = {}
            for key, arr in cand_arrays.items():
                value = arr[i]

                # scalar case
                if np.isscalar(value) or np.ndim(value) == 0:
                    if np.issubdtype(arr.dtype, np.integer):
                        cand[key] = int(value)
                    elif np.issubdtype(arr.dtype, np.floating):
                        cand[key] = float(value)
                    else:
                        cand[key] = value.item() if hasattr(value, "item") else value

                # array-valued case
                else:
                    value = np.asarray(value)

                    if np.issubdtype(value.dtype, np.integer):
                        cand[key] = value.astype(np.int64).tolist()
                    elif np.issubdtype(value.dtype, np.floating):
                        cand[key] = value.astype(np.float64).tolist()
                    else:
                        cand[key] = value.tolist()

            archive_candidates.append(cand)

        archive_weights = np.asarray(file["archive_weights"]["weights"], dtype=np.float64)
        archive_weights = archive_weights / np.sum(archive_weights)

        raw_files = np.asarray(file["archive_phase_files"]["files"])
        archive_phase_files = []
        for value in raw_files:
            if isinstance(value, bytes):
                relpath = value.decode("utf-8")
            else:
                relpath = str(value)
            archive_phase_files.append(os.path.join(archive_dir, relpath))

    if len(archive_candidates) != len(archive_weights):
        raise ValueError("archive_candidates and archive_weights have inconsistent lengths.")
    if len(archive_candidates) != len(archive_phase_files):
        raise ValueError("archive_candidates and archive_phase_files have inconsistent lengths.")

    return {
        "archive_candidates": archive_candidates,
        "archive_weights": archive_weights,
        "archive_phase_files": archive_phase_files,
    }