import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from AnalysisTools import get_pareto_front
import pandas as pd
import numpy as np
import h5py


def _normalize_variable_bounds(variable_columns, bounds=None):
    """
    Normalize variable bounds to a dict mapping each variable to (low, high).

    Parameters
    ----------
    variable_columns : list[str]
        decision variable column names
    bounds : dict or None
        bounds dictionary like {var: [low, high], ...}

    Returns
    -------
    bounds_norm : dict or None
        normalized bounds dictionary {var: (low, high), ...}
    """
    if bounds is None:
        return None

    bounds_norm = {}
    for var in variable_columns:
        if var not in bounds:
            continue
        low, high = bounds[var]
        low = float(low)
        high = float(high)
        if high < low:
            low, high = high, low
        bounds_norm[var] = (low, high)

    return bounds_norm


def _clean_decision_dataframe(df, variable_columns):
    """
    Keep only decision-variable columns and drop rows with NaN/inf.

    Parameters
    ----------
    df : pandas.DataFrame
        dataframe containing optimization results
    variable_columns : list[str]
        decision variable column names

    Returns
    -------
    df_plot : pandas.DataFrame
        cleaned dataframe containing only decision variables
    """
    df_plot = df[variable_columns].copy()

    for col in variable_columns:
        df_plot[col] = pd.to_numeric(df_plot[col], errors="coerce")

    df_plot = df_plot.replace([np.inf, -np.inf], np.nan)
    df_plot = df_plot.dropna(axis=0, how="any").reset_index(drop=True)

    return df_plot


def plot_decision_variable_matrix(
    df,
    variable_columns,
    bounds=None,
    bins=12,
    title="Include Variable Bounds",
    figsize=None,
    point_size=18,
    point_alpha=0.9,
    hist_alpha=0.7,
    color="C0",
):
    """
    Plot a ParetoBench-style decision-variable matrix.

    The diagonal contains histograms of each decision variable.
    The off-diagonal contains pairwise scatter plots.
    Red dashed rectangles show the variable bounds.

    Parameters
    ----------
    df : pandas.DataFrame
        dataframe containing the decision-variable values to plot
    variable_columns : list[str]
        decision variable column names
    bounds : dict or None
        bounds dictionary like {var: [low, high], ...}
    bins : int
        number of histogram bins on the diagonal
    title : str
        figure title
    figsize : tuple or None
        matplotlib figure size
    point_size : float
        scatter marker size
    point_alpha : float
        scatter marker alpha
    hist_alpha : float
        histogram alpha
    color : str
        matplotlib color for points and histograms

    Returns
    -------
    fig : matplotlib.figure.Figure
        output figure
    axes : np.ndarray
        array of subplot axes
    """
    df_plot = _clean_decision_dataframe(df, variable_columns)
    bounds_norm = _normalize_variable_bounds(variable_columns, bounds=bounds)

    n_var = len(variable_columns)
    if figsize is None:
        figsize = (2.2 * n_var, 2.2 * n_var)

    fig, axes = plt.subplots(n_var, n_var, figsize=figsize)
    if n_var == 1:
        axes = np.array([[axes]])

    for i, yvar in enumerate(variable_columns):
        for j, xvar in enumerate(variable_columns):
            ax = axes[i, j]

            if i == j:
                x = df_plot[xvar].to_numpy(dtype=float)
                ax.hist(x, bins=bins, alpha=hist_alpha, color=color)

                if bounds_norm is not None and xvar in bounds_norm:
                    xlo, xhi = bounds_norm[xvar]
                    ax.set_xlim(xlo, xhi)

                    ylo, yhi = ax.get_ylim()
                    rect = Rectangle(
                        (xlo, ylo),
                        xhi - xlo,
                        yhi - ylo,
                        fill=False,
                        edgecolor="red",
                        linestyle="--",
                        linewidth=1.0,
                        alpha=0.5,
                    )
                    ax.add_patch(rect)

            else:
                x = df_plot[xvar].to_numpy(dtype=float)
                y = df_plot[yvar].to_numpy(dtype=float)

                ax.scatter(x, y, s=point_size, alpha=point_alpha, color=color)

                if bounds_norm is not None and xvar in bounds_norm and yvar in bounds_norm:
                    xlo, xhi = bounds_norm[xvar]
                    ylo, yhi = bounds_norm[yvar]
                    ax.set_xlim(xlo, xhi)
                    ax.set_ylim(ylo, yhi)

                    rect = Rectangle(
                        (xlo, ylo),
                        xhi - xlo,
                        yhi - ylo,
                        fill=False,
                        edgecolor="red",
                        linestyle="--",
                        linewidth=1.0,
                        alpha=0.5,
                    )
                    ax.add_patch(rect)

            if j == 0:
                ax.set_ylabel(yvar)
            else:
                ax.set_yticklabels([])

            if i == n_var - 1:
                ax.set_xlabel(xvar)
            else:
                ax.set_xticklabels([])

    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    return fig, axes


def plot_pareto_decision_variable_matrix(
    df,
    variable_columns,
    objective_columns,
    bounds=None,
    tie_tol=0.0,
    bins=12,
    title="Include Variable Bounds",
    figsize=None,
    point_size=18,
    point_alpha=0.9,
    hist_alpha=0.7,
    color="C0",
):
    """
    Compute the Pareto front from the dataframe and plot the decision-variable
    matrix only for the Pareto-front individuals.

    Parameters
    ----------
    df : pandas.DataFrame
        dataframe containing variables and objectives
    variable_columns : list[str]
        decision variable column names
    objective_columns : list[str]
        objective column names used to compute the Pareto front
    bounds : dict or None
        bounds dictionary like {var: [low, high], ...}
    tie_tol : float
        tolerance used when computing the Pareto front
    bins : int
        number of histogram bins on the diagonal
    title : str
        figure title
    figsize : tuple or None
        matplotlib figure size
    point_size : float
        scatter marker size
    point_alpha : float
        scatter marker alpha
    hist_alpha : float
        histogram alpha
    color : str
        matplotlib color for points and histograms

    Returns
    -------
    fig : matplotlib.figure.Figure
        output figure
    axes : np.ndarray
        array of subplot axes
    df_all : pandas.DataFrame
        dataframe with the added is_pareto column
    df_pareto : pandas.DataFrame
        Pareto-front dataframe
    """
    df_all, df_pareto = get_pareto_front(df, objective_columns, tie_tol=tie_tol)

    fig, axes = plot_decision_variable_matrix(
        df=df_pareto,
        variable_columns=variable_columns,
        bounds=bounds,
        bins=bins,
        title=title,
        figsize=figsize,
        point_size=point_size,
        point_alpha=point_alpha,
        hist_alpha=hist_alpha,
        color=color,
    )

    return fig, axes, df_all, df_pareto