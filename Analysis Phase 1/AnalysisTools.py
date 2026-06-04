import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def load_phase1_h5(filepath):
    """
    Load a Phase-1 H5 results file saved by save_ga_run_to_h5.

    Parameters
    ----------
    filepath : str
        path to the Phase-1 results H5 file

    Returns
    -------
    data : dict
        dictionary containing:
        - vars : dict of variable arrays
        - objs : dict of objective arrays
        - extras : dict of extra arrays if present
        - metadata : dict of file attributes
    """
    data = {
        "vars": {},
        "objs": {},
        "extras": {},
        "metadata": {},
    }

    with h5py.File(filepath, "r") as file:
        for key, value in file.attrs.items():
            data["metadata"][key] = value

        if "vars" in file:
            for key in file["vars"].keys():
                data["vars"][key] = np.asarray(file["vars"][key])

        if "objs" in file:
            for key in file["objs"].keys():
                data["objs"][key] = np.asarray(file["objs"][key])

        if "extras" in file:
            for key in file["extras"].keys():
                data["extras"][key] = np.asarray(file["extras"][key])

    return data


def infer_generation_index(n_rows, population_size):
    """
    Infer the generation index from row number and population size.

    Parameters
    ----------
    n_rows : int
        number of rows in the dataframe
    population_size : int
        NSGA-II population size

    Returns
    -------
    generation : np.ndarray
        integer array of generation indices starting at 0
    """
    if population_size <= 0:
        raise ValueError("population_size must be positive")

    return np.arange(n_rows, dtype=int) // population_size


def build_phase1_dataframe(h5_data, population_size=None, drop_infs=False):
    """
    Build a single dataframe from Phase-1 H5 data.

    Parameters
    ----------
    h5_data : dict
        output dictionary from load_phase1_h5
    population_size : int or None
        population size used to infer generation index
    drop_infs : bool
        whether to drop rows containing inf values in numeric columns

    Returns
    -------
    df : pandas.DataFrame
        dataframe containing variables, objectives, extras,
        evaluation index, and optionally generation index
    """
    blocks = []

    if len(h5_data["vars"]) > 0:
        blocks.append(pd.DataFrame(h5_data["vars"]))

    if len(h5_data["objs"]) > 0:
        blocks.append(pd.DataFrame(h5_data["objs"]))

    if len(h5_data["extras"]) > 0:
        blocks.append(pd.DataFrame(h5_data["extras"]))

    if len(blocks) == 0:
        raise ValueError("No variables, objectives, or extras were found in the H5 data.")

    df = pd.concat(blocks, axis=1)

    df["evaluation"] = np.arange(len(df), dtype=int)

    if population_size is not None:
        df["generation"] = infer_generation_index(len(df), population_size)

    if drop_infs:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=numeric_cols).reset_index(drop=True)

        df["evaluation"] = np.arange(len(df), dtype=int)
        if population_size is not None:
            df["generation"] = infer_generation_index(len(df), population_size)

    return df


def load_phase1_dataframe(filepath, population_size=None, drop_infs=False):
    """
    Convenience wrapper to load a Phase-1 H5 file directly into a dataframe.

    Parameters
    ----------
    filepath : str
        path to the Phase-1 results H5 file
    population_size : int or None
        population size used to infer generation index
    drop_infs : bool
        whether to drop rows containing inf values in numeric columns

    Returns
    -------
    df : pandas.DataFrame
        dataframe containing the Phase-1 results
    metadata : dict
        metadata stored in the H5 file
    """
    h5_data = load_phase1_h5(filepath)
    df = build_phase1_dataframe(
        h5_data,
        population_size=population_size,
        drop_infs=drop_infs,
    )
    return df, h5_data["metadata"]


def load_phase1_dataframe_from_csv(csv_path, population_size=None, drop_infs=True):
    """
    Load Phase-1 GA results from a CSV file.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file.
    population_size : int or None
        If provided, trim to the last complete generation.
    drop_infs : bool
        If True, remove rows containing inf or -inf in numeric columns.

    Returns
    -------
    df : pandas.DataFrame
        Loaded dataframe.
    metadata : dict
        Minimal metadata reconstructed from the CSV.
    """
    df = pd.read_csv(csv_path)

    if drop_infs:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        mask_finite = np.isfinite(df[numeric_cols]).all(axis=1)
        df = df.loc[mask_finite].copy()

    if population_size is not None and population_size > 0:
        n_full_rows = (len(df) // population_size) * population_size
        df = df.iloc[:n_full_rows].copy()

    metadata = {
        "source": "csv",
        "csv_path": csv_path,
        "population_size": population_size,
        "n_rows": len(df),
        "n_completed_generations": (
            len(df) // population_size if population_size is not None and population_size > 0 else None
        ),
    }

    return df, metadata


def nondominated_mask_min(F, tie_tol=0.0):
    """
    Return the non-dominated mask for a minimization problem.

    Parameters
    ----------
    F : array
        objective array of shape (N, M)
    tie_tol : float
        tolerance used when comparing objective values

    Returns
    -------
    nd_mask : array
        boolean mask selecting the Pareto-optimal rows
    """
    F = np.asarray(F, dtype=float)
    N = F.shape[0]
    nd_mask = np.ones(N, dtype=bool)

    if tie_tol > 0:
        def dominates(a, b):
            return np.all(a <= b + tie_tol) and np.any(a < b - tie_tol)
    else:
        def dominates(a, b):
            return np.all(a <= b) and np.any(a < b)

    for i in range(N):
        if not nd_mask[i]:
            continue
        Fi = F[i]
        for j in range(N):
            if i == j:
                continue
            if dominates(F[j], Fi):
                nd_mask[i] = False
                break

    return nd_mask


def get_pareto_front(df, objective_columns, tie_tol=0.0):
    """
    Add Pareto information to a dataframe and return the Pareto subset.

    Parameters
    ----------
    df : pandas.DataFrame
        dataframe containing the optimization results
    objective_columns : list[str]
        list of objective column names
    tie_tol : float
        tolerance used when comparing objective values

    Returns
    -------
    df_all : pandas.DataFrame
        copy of the dataframe with a new boolean column 'is_pareto'
    df_pareto : pandas.DataFrame
        dataframe containing only the Pareto-optimal rows
    """
    F = df[objective_columns].to_numpy(dtype=float)
    nd_mask = nondominated_mask_min(F, tie_tol=tie_tol)

    df_all = df.copy()
    df_all["is_pareto"] = nd_mask
    df_pareto = df_all.loc[df_all["is_pareto"]].copy()

    return df_all, df_pareto



def make_hv_reference_point(df, objective_columns, margin=0.05):
    """
    Build a fixed hypervolume reference point for minimization objectives.

    Parameters
    ----------
    df : pandas.DataFrame
        dataframe containing the optimization results
    objective_columns : list[str]
        list of objective column names
    margin : float
        fractional margin added beyond the worst observed value

    Returns
    -------
    ref_point : np.ndarray
        reference point for hypervolume calculation
    """
    F = df[objective_columns].to_numpy(dtype=float)

    fmin = np.min(F, axis=0)
    fmax = np.max(F, axis=0)

    span = fmax - fmin
    span = np.where(span > 0, span, 1.0)

    ref_point = fmax + margin * span
    return ref_point


def _filter_points_inside_reference(F, ref_point):
    """
    Keep only points that are componentwise better than the reference point.
    """
    mask = np.all(F <= ref_point[None, :], axis=1)
    return F[mask]


def compute_hypervolume_mc(
    F,
    ref_point,
    *,
    tie_tol=0.0,
    n_samples=20000,
    seed=12345,
):
    """
    Estimate hypervolume for minimization objectives using Monte Carlo sampling.

    Parameters
    ----------
    F : array
        objective array of shape (N, M)
    ref_point : array
        reference point defining the dominated hyper-rectangle upper corner
    tie_tol : float
        tolerance used in the nondominance check
    n_samples : int
        number of Monte Carlo samples
    seed : int
        RNG seed for reproducibility

    Returns
    -------
    hv : float
        estimated hypervolume
    n_pareto : int
        number of nondominated points used
    """
    F = np.asarray(F, dtype=float)
    ref_point = np.asarray(ref_point, dtype=float)

    if F.ndim != 2:
        raise ValueError("F must be a 2D array")

    if F.shape[0] == 0:
        return 0.0, 0

    # Keep only points that lie inside the reference box
    F = _filter_points_inside_reference(F, ref_point)
    if F.shape[0] == 0:
        return 0.0, 0

    # Keep only nondominated points
    nd_mask = nondominated_mask_min(F, tie_tol=tie_tol)
    F_nd = F[nd_mask]

    # Lower corner of the bounding box for MC integration
    lower = np.min(F_nd, axis=0)
    upper = ref_point.copy()

    widths = upper - lower
    if np.any(widths <= 0):
        return 0.0, F_nd.shape[0]

    box_volume = float(np.prod(widths))

    rng = np.random.default_rng(seed)
    samples = rng.random((n_samples, F_nd.shape[1])) * widths[None, :] + lower[None, :]

    # A sample is dominated if there exists a Pareto point p such that p <= sample in all objectives
    dominated = np.any(np.all(F_nd[:, None, :] <= samples[None, :, :], axis=2), axis=0)

    hv = box_volume * np.mean(dominated)
    return float(hv), F_nd.shape[0]


def compute_hypervolume_history_mc(
    df,
    objective_columns,
    population_size,
    ref_point,
    *,
    tie_tol=0.0,
    n_samples=20000,
    seed=12345,
    cumulative=True,
):
    """
    Compute Monte Carlo hypervolume evolution generation by generation.

    Parameters
    ----------
    df : pandas.DataFrame
        dataframe containing optimization results
    objective_columns : list[str]
        list of objective column names
    population_size : int
        NSGA-II population size used to infer generations if needed
    ref_point : array
        fixed hypervolume reference point
    tie_tol : float
        tolerance used in the nondominance check
    n_samples : int
        number of Monte Carlo samples per generation
    seed : int
        RNG seed for reproducibility
    cumulative : bool
        if True, use all points up to each generation;
        if False, use only that generation's points

    Returns
    -------
    hv_df : pandas.DataFrame
        dataframe with columns:
        - generation
        - n_rows
        - n_pareto
        - hypervolume
    """
    df_local = df.copy()

    if "generation" not in df_local.columns:
        df_local["generation"] = np.arange(len(df_local), dtype=int) // population_size

    rows = []
    generations = np.sort(df_local["generation"].unique())

    for gen in generations:
        if cumulative:
            df_gen = df_local.loc[df_local["generation"] <= gen]
        else:
            df_gen = df_local.loc[df_local["generation"] == gen]

        F = df_gen[objective_columns].to_numpy(dtype=float)

        hv, n_pareto = compute_hypervolume_mc(
            F,
            ref_point=ref_point,
            tie_tol=tie_tol,
            n_samples=n_samples,
            seed=seed,
        )

        rows.append({
            "generation": int(gen),
            "n_rows": int(len(df_gen)),
            "n_pareto": int(n_pareto),
            "hypervolume": float(hv),
        })

    return pd.DataFrame(rows)


def plot_zeroth_order_intensity_map(
    phi1_err_min=-0.3,
    phi1_err_max=0.3,
    phi2_err_min=-0.3,
    phi2_err_max=0.3,
    npts=400,
    normalize=True,
    show=True,
):
    """
    Plot the zeroth-order diffraction intensity for a 4-level phase system
    built from two etched plates with phase errors in the pi/2 and pi levels.

    Model:
        alpha' = pi/2 - dphi1
        beta'  = pi   - dphi2

        A0 = (1/4) * (1 + exp(i alpha')) * (1 + exp(i beta'))
        I0 = |A0|^2

    Equivalent closed form:
        I0 = cos^2(pi/4 - dphi1/2) * sin^2(dphi2/2)

    Parameters
    ----------
    phi1_err_min, phi1_err_max : float
        Range of phase error for the pi/2 plate, in radians.
    phi2_err_min, phi2_err_max : float
        Range of phase error for the pi plate, in radians.
    npts : int
        Number of grid points along each axis.
    normalize : bool
        If True, normalize intensity to its maximum value on the plotted grid.
    show : bool
        If True, display the plot.

    Returns
    -------
    Phi1, Phi2, I0 : 2D ndarrays
        Meshgrid arrays and the computed zeroth-order intensity map.
    """
    # Build phase-error grid
    phi1 = np.linspace(phi1_err_min, phi1_err_max, npts)
    phi2 = np.linspace(phi2_err_min, phi2_err_max, npts)
    Phi1, Phi2 = np.meshgrid(phi1, phi2)

    # Closed-form zeroth-order intensity
    I0 = np.cos(np.pi / 4 - Phi1 / 2)**2 * np.sin(Phi2 / 2)**2

    if normalize:
        max_val = np.max(I0)
        if max_val > 0:
            I0 = I0 / max_val

    # Plot
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(
        I0,
        origin="lower",
        extent=[phi1_err_min, phi1_err_max, phi2_err_min, phi2_err_max],
        aspect="auto",
        cmap = 'jet'
    )

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(r"Zeroth-order intensity $I_0$", fontsize=12)

    ax.set_xlabel(r"Phase error in $\phi_1$ (rad)", fontsize=12)
    ax.set_ylabel(r"Phase error in $\phi_2$ (rad)", fontsize=12)
    ax.set_title(r"Zeroth-order diffraction intensity map", fontsize=13)

    plt.tight_layout()

    if show:
        plt.show()

    return Phi1, Phi2, I0


def zerothOrder(phase, field):
    """
    Determines the intensity of the DC field that is transmitted to the FP
    Uses the faster method described in :
    https://www.sciencedirect.com/topics/mathematics/diffraction-efficiency?

    Parameters
    ----------
    phase : np.array
        phaseplate mask [-pi, pi]
    field : np.array
        input beam field that is already masked

    Returns
    -------
    intensity : float
        intensity of the transmitted DC component

    """
    amplitude = np.sum(np.exp(1j * phase) * field)

    intensity = np.abs(amplitude)**2

    return intensity
def phaseFromDepth(depth, wavelength = 262e-9, nUVFS = 1.5014613746747054, nAIR = 1.0002950541290963):
    """
    Convert an etch depth into the corresponding optical phase shift.
    Useful for estimating fabrication-induced phase errors from depth errors.

    Parameters
    ----------
    depth : float
        etch depth in meters
    wavelength : float
        wavelength of the light in meters
    nUVFS : float
        refractive index of UV fused silica
    nAIR : float
        refractive index of air

    Returns
    -------
    phase : float
        optical phase shift in radians corresponding to the depth
    """
    
    return depth * 2 * np.pi * (nUVFS - nAIR) / (wavelength)

def zerothOrderTolerance(phase, field, tolerance = 10e-9):
    """
    Determines the intensity of the DC field that is transmitted to the FP
    This is tested for a phase plate that has an error in depth etch of 10nm
    Uses the faster method described in :
    https://www.sciencedirect.com/topics/mathematics/diffraction-efficiency?
    
    Parameters
    ----------
    phase : np.array
        phaseplate mask [-pi, pi]
    field : np.array
        input beam field that is already masked
    tolerance : float
        Error in etching depth to test for 

    Returns
    -------
    intensity : float
        intensity of the transmitted DC component

    """

    # ——— Determine the new phase plate for the etching error ———
    
    phaseTolerance = phase * (1 - np.ones(phase.shape) * phaseFromDepth(tolerance)/np.pi)
    print(np.unique(phaseTolerance))
    print('Expected change in the phase', phaseFromDepth(tolerance))
    # ——— Determine the zeroth order intensity with the tolerance error ———
    intensity = zerothOrder(phaseTolerance, field)
    
    return intensity