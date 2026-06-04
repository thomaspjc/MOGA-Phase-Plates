import h5py
import numpy as np
import pandas as pd

def nondominated_mask_min(F, tie_tol=0.0):
    """
    Return the non-dominated mask for a minimization problem.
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


def select_phase2_candidates(
    df,
    objective_columns,
    max_archive=20,
    tie_tol=0.0,
    pad_mode="distance",
    eps=1e-30,
):
    """
    Select the Phase-2 archive candidates from Phase-1 results.

    Rule:
    - Always include the full Pareto front
    - If Pareto size is smaller than max_archive, add dominated points
      until max_archive is reached
    - If Pareto size is larger than max_archive, still keep the full Pareto front

    Parameters
    ----------
    df : pandas.DataFrame
        dataframe containing Phase-1 variables and objectives
    objective_columns : list[str]
        list of objective column names
    max_archive : int
        desired minimum archive size
    tie_tol : float
        tolerance used in the nondominance comparison
    pad_mode : str
        method used to rank dominated points when padding
        currently supports:
        - "distance": normalized distance to ideal point
        - "normsum": normalized sum of objectives
    eps : float
        small value to avoid division by zero

    Returns
    -------
    df_selected : pandas.DataFrame
        selected candidate dataframe for Phase 2
    df_pareto : pandas.DataFrame
        full Pareto-front dataframe
    """
    if max_archive <= 0:
        raise ValueError("max_archive must be positive")

    F = df[objective_columns].to_numpy(dtype=float)
    nd_mask = nondominated_mask_min(F, tie_tol=tie_tol)

    df_all = df.copy().reset_index(drop=False)
    df_all.rename(columns={"index": "original_index"}, inplace=True)

    df_pareto = df_all.loc[nd_mask].copy().reset_index(drop=True)
    df_dom = df_all.loc[~nd_mask].copy().reset_index(drop=True)

    # Start with the full Pareto front no matter what
    df_selected = df_pareto.copy()
    df_selected["selected_for_phase2"] = True
    df_selected["selection_source"] = "pareto"

    n_pareto = len(df_pareto)

    # If Pareto already exceeds max_archive, keep all of it
    if n_pareto >= max_archive:
        return df_selected, df_pareto

    # Otherwise pad with dominated points
    n_needed = max_archive - n_pareto
    if len(df_dom) == 0:
        return df_selected, df_pareto

    F_all = df_all[objective_columns].to_numpy(dtype=float)
    fmin = np.min(F_all, axis=0)
    fmax = np.max(F_all, axis=0)
    span = fmax - fmin
    span = np.where(span > 0, span, 1.0)

    F_dom = df_dom[objective_columns].to_numpy(dtype=float)
    F_dom_norm = (F_dom - fmin[None, :]) / (span[None, :] + eps)

    if pad_mode == "normsum":
        score = np.sum(F_dom_norm, axis=1)
    elif pad_mode == "distance":
        score = np.sqrt(np.sum(F_dom_norm**2, axis=1))
    else:
        raise ValueError("pad_mode must be 'distance' or 'normsum'")

    order = np.argsort(score)
    df_extra = df_dom.iloc[order[:n_needed]].copy().reset_index(drop=True)
    df_extra["selected_for_phase2"] = True
    df_extra["selection_source"] = "dominated_pad"

    df_selected = pd.concat([df_selected, df_extra], axis=0, ignore_index=True)

    return df_selected, df_pareto


def DataFrameFromResultsH5(results_h5, include_extras=True):
    """
    Load the Phase-1 results H5 file into a pandas dataframe.

    Parameters
    ----------
    results_h5 : str
        path to the saved results H5 file
    include_extras : bool
        whether to also load columns stored in the /extras group

    Returns
    -------
    df : pandas.DataFrame
        dataframe containing the variables and objectives from the H5 file
    """
    data = {}

    with h5py.File(results_h5, "r") as file:
        if "vars" in file:
            for key in file["vars"].keys():
                data[key] = np.asarray(file["vars"][key])

        if "objs" in file:
            for key in file["objs"].keys():
                data[key] = np.asarray(file["objs"][key])

        if include_extras and "extras" in file:
            for key in file["extras"].keys():
                values = np.asarray(file["extras"][key])

                # Decode byte strings if needed
                if values.dtype.kind == "S":
                    values = values.astype(str)

                data[key] = values

    if len(data) == 0:
        raise ValueError("No variables, objectives, or extras were found in the H5 file.")

    df = pd.DataFrame(data)
    df["evaluation"] = np.arange(len(df), dtype=int)

    return df