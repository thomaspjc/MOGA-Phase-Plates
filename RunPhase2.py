#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on April 6 2026

Run Phase 2 of the hybrid GA-IFTA optimization from a YAML config.

@author: Thomas Jogand-Coulomb
"""

import os
import time
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
from tqdm.auto import trange
from xopt import Xopt, Evaluator, VOCS
from xopt.generators.ga import NSGA2Generator

from Writers import LoadPhase1YAML, save_ga_run_to_h5, LoadPhase2ArchiveIndex
from PrecomputeOptics import LoadPrecomputedContext
from Eval_GA_Phase_2 import HybridGA_Phase2, init_worker_phase2


def BuildVOCS(config):
    """
    Build the VOCS object from the YAML configuration.

    Parameters
    ----------
    config : dict
        loaded Phase-2 YAML configuration

    Returns
    -------
    vocs : VOCS
        Xopt VOCS object
    """
    return VOCS(
        variables=config["vocs"]["variables"],
        objectives=config["vocs"]["objectives"],
    )


def detect_progress_mode(config=None):
    """
    Determine how progress should be displayed.

    Priority:
    1. explicit config setting if provided
    2. PBS environment detection
    3. interactive stdout detection
    4. fallback to plain printing
    """
    import sys

    if config is not None:
        mode = config.get("run", {}).get("progress_mode", "auto")
        if mode != "auto":
            return mode

    if "PBS_JOBID" in os.environ:
        return "pbs"

    if sys.stdout.isatty():
        return "notebook"

    return "plain"



def BuildWorkerContextPhase2(config, optics_context, archive_data):
    """
    Build the worker context dictionary used by init_worker in Phase 2.
    """
    context = {}

    # --- Precomputed optics ---
    context.update(optics_context)

    # --- Promote metadata from optics_context["meta"] if present ---
    meta = optics_context.get("meta", {})
    for key, value in meta.items():
        context[key] = value

    # --- Normalize naming conventions ---
    if "mask_size" not in context and "maskSize" in context:
        context["mask_size"] = context["maskSize"]

    # --- Archive data ---
    context["archive_candidates"] = archive_data["archive_candidates"]
    context["archive_phase_files"] = archive_data["archive_phase_files"]
    context["archive_weights"] = archive_data["archive_weights"]

    # --- IFTA settings ---
    context["iteration"] = config["ifta"]["iteration"]
    context["steps"] = config["ifta"]["steps"]
    context["size"] = config["ifta"]["size"]
    context["fftw_threads"] = config["ifta"]["fftw_threads"]
    context["fftw_flags"] = tuple(config["ifta"]["fftw_flags"])

    # --- Beamline settings ---
    context["wavelength"] = config["beamline"]["wavelength"]
    context["w0"] = config["beamline"]["w0"]
    context["extent"] = config["beamline"]["extent"]
    context["mask_size"] = config["beamline"]["mask_size"]
    context["z"] = config["beamline"]["z"]
    context["z0"] = config["beamline"]["z0"]
    context["f"] = config["beamline"]["f"]
    context["nProp"] = config["beamline"]["nProp"]
    context["nLens"] = config["beamline"]["nLens"]

    # --- Phase 2 settings ---
    context["sampling_mode"] = config["phase2"]["sampling_mode"]
    context["perturb_wrap"] = config["phase2"]["perturb_wrap"]

    # --- Objective settings ---
    context["truncRadius"] = config["objectives"]["truncRadius"]
    context["clip"] = config["objectives"]["clip"]
    context["tolerance"] = config["objectives"]["tolerance"]

    return context


def main(config_path):
    """
    Main Phase-2 run function.

    Parameters
    ----------
    config_path : str
        path to the YAML configuration file

    Returns
    -------
    None
    """
    # --- Load config ---
    config = LoadPhase1YAML(config_path)

    run_dir = config["run"]["run_dir"]
    os.makedirs(run_dir, exist_ok=True)

    # --- Load fixed data ---
    optics_context = LoadPrecomputedContext(config["files"]["precomputed_context_h5"])
    archive_data = LoadPhase2ArchiveIndex(config["files"]["archive_index_h5"])

    # --- Build worker context ---
    worker_context = BuildWorkerContextPhase2(config, optics_context, archive_data)

    # --- Build VOCS ---
    vocs = BuildVOCS(config)

    # --- Build generator ---
    generator = NSGA2Generator(
        vocs=vocs,
        population_size=config["ga"]["population_size"],
        deduplicate_output=config["ga"]["deduplicate_output"],
    )

    # --- Build multiprocessing executor ---
    mp_ctx = mp.get_context("spawn")

    with ProcessPoolExecutor(
        max_workers=config["ga"]["population_size"],
        mp_context=mp_ctx,
        initializer=init_worker_phase2,
        initargs=(worker_context,),
    ) as executor:

        evaluator = Evaluator(function=HybridGA_Phase2, executor=executor)
        evaluator.max_workers = config["ga"]["population_size"]

        xopt = Xopt(
            generator=generator,
            evaluator=evaluator,
            vocs=vocs,
        )

        n_generations = config["ga"]["n_generations"]
        checkpoint_csv = config["files"]["checkpoint_csv"]

        metadataSaved = {
            "population_size": config["ga"]["population_size"],
            "n_generations": config["ga"]["n_generations"],
            "iteration": config["ifta"]["iteration"],
            "archive_index_h5": config["files"]["archive_index_h5"],
        }

        for gen in trange(n_generations, desc="NSGA-II generations"):
            xopt.step()

            # Save cumulative checkpoint after each generation
            xopt.data.to_csv(checkpoint_csv, index=False)

        # --- Final saves ---
        xopt.data.to_csv(checkpoint_csv, index=False)

        save_ga_run_to_h5(
            df=xopt.data,
            filepath=config["files"]["results_h5"],
            variables=list(config["vocs"]["variables"].keys()),
            objectives=list(config["vocs"]["objectives"].keys()),
            extras=[],
            metadata=metadataSaved,
        )

        print("Phase 2 optimization complete.")
        print(f"Checkpoint CSV saved to: {checkpoint_csv}")
        print(f"Final Results saved to: {config['files']['results_h5']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 2 of the hybrid GA-IFTA optimization.")
    parser.add_argument(
        "--config",
        required=True,
        type=str,
        help="Path to the Phase-2 YAML configuration file",
    )
    args = parser.parse_args()

    main(args.config)