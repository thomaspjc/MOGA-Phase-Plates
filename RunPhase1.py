#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on April 3 2026

Run Phase 1 of the hybrid GA-IFTA optimization from a YAML config.

@author: Thomas Jogand-Coulomb
"""

import os
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

from xopt import Xopt, Evaluator, VOCS
from xopt.generators.ga import NSGA2Generator

from Writers import LoadPhase1YAML, save_ga_run_to_h5
from PrecomputeOptics import LoadPrecomputedContext
from Eval_GA_Phase_1 import HybridGA, init_worker
from tqdm import trange
import time
import pandas as pd


def BuildVOCS(config):
    """
    Build the VOCS object from the YAML configuration.

    Parameters
    ----------
    config : dict
        loaded Phase-1 YAML configuration

    Returns
    -------
    vocs : VOCS
        Xopt VOCS object
    """
    return VOCS(
        variables=config["vocs"]["variables"],
        objectives=config["vocs"]["objectives"],
    )




def BuildWorkerContext(config, optics_context):
    """
    Build the worker context dictionary used by init_worker.

    Parameters
    ----------
    config : dict
        loaded Phase-1 YAML configuration
    optics_context : dict
        dictionary loaded from the precomputed optics file

    Returns
    -------
    context : dict
        worker context dictionary
    """
    context = {}

    # --- Precomputed optics ---
    context.update(optics_context)


    # --- IFTA settings ---
    context["iteration"] = config["ifta"]["iteration"]
    context["steps"] = config["ifta"]["steps"]
    context["size"] = config["ifta"]["size"]
    context["fftw_threads"] = config["ifta"]["fftw_threads"]
    context["fftw_flags"] = config["ifta"]["fftw_flags"]
    context["seeds"] = config["ifta"]["seeds"]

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
    context["dtype"] = config["beamline"]["dtype"]

    # --- Objective settings ---
    context["truncRadius"] = config["objectives"]["truncRadius"]
    context["clip"] = config["objectives"]["clip"]
    context["tolerance"] = config["objectives"]["tolerance"]

    return context

def LoadCheckpointData(checkpoint_csv, population_size):
    """
    Load checkpoint CSV and trim to the last complete generation.

    Parameters
    ----------
    checkpoint_csv : str
        path to the checkpoint CSV
    population_size : int
        NSGA-II population size

    Returns
    -------
    df_checkpoint : pandas.DataFrame or None
        trimmed checkpoint dataframe, or None if no checkpoint exists
    n_completed_generations : int
        number of completed generations represented in the checkpoint
    """
    if not os.path.exists(checkpoint_csv):
        return None, 0

    df_checkpoint = pd.read_csv(checkpoint_csv)

    if len(df_checkpoint) == 0:
        return None, 0

    n_full_rows = (len(df_checkpoint) // population_size) * population_size
    df_checkpoint = df_checkpoint.iloc[:n_full_rows].copy()

    n_completed_generations = len(df_checkpoint) // population_size

    if len(df_checkpoint) == 0:
        return None, 0

    return df_checkpoint, n_completed_generations


def build_generator(config, vocs, checkpoint_file=None):
    ga_cfg = config["ga"]
    output_dir = ga_cfg["generator_output_dir"]
    checkpoint_freq = ga_cfg.get("checkpoint_freq", 1)

    if checkpoint_file:
        # Restore full generator state from checkpoint
        generator = NSGA2Generator(
            checkpoint_file=checkpoint_file,
            output_dir=output_dir,
            population_size=ga_cfg["population_size"],
            deduplicate_output=ga_cfg["deduplicate_output"],
        )

    else:
        # Fresh generator
        generator = NSGA2Generator(
            vocs=vocs,
            population_size=ga_cfg["population_size"],
            deduplicate_output=ga_cfg["deduplicate_output"],
            output_dir=output_dir,
            checkpoint_freq=checkpoint_freq,
        )

    return generator


def main(config_path, loadCheckpoint = False):
    """
    Main Phase-1 run function.

    Parameters
    ----------
    config_path : str
        path to the YAML configuration file
    loadCheckpoint : str or bool
        path to the checkpoint CSV to load, or False if no checkpoint should be loaded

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

    # --- Build worker context ---
    worker_context = BuildWorkerContext(config, optics_context)

    # --- Build VOCS ---
    vocs = BuildVOCS(config)

    checkpoint_csv = config["files"]["checkpoint_csv"]
    n_generations = config["ga"]["n_generations"]
    population_size = config["ga"]["population_size"]
    generator_output_dir = config["ga"]["generator_output_dir"]

    # Determine which generator checkpoint to use

    if loadCheckpoint:
        checkpoint_file = loadCheckpoint #This is a .txt generated from xopt not the csv
    else:
        checkpoint_file = None

    # --- Build multiprocessing executor ---
    mp_ctx = mp.get_context("spawn")

    with ProcessPoolExecutor(
        max_workers=config["ga"]["population_size"],
        mp_context=mp_ctx,
        initializer=init_worker,
        initargs=(worker_context,),
    ) as executor:

        evaluator = Evaluator(function=HybridGA, executor=executor)
        evaluator.max_workers = population_size

        generator = build_generator(config, vocs, checkpoint_file=checkpoint_file)

        xopt = Xopt(
            generator=generator,
            evaluator=evaluator,
            vocs=vocs,
        )
        
        metadataSaved = {"population_size": population_size,
                 "n_generations": n_generations,
                 "iteration": config["ifta"]["iteration"],
                }
        """
        if loadCheckpoint:
            df_checkpoint, n_completed_generations = LoadCheckpointData(
                loadCheckpoint,
                population_size=config["ga"]["population_size"],
            )

            if df_checkpoint is None:
                raise FileNotFoundError(f"Checkpoint file not found or empty: {loadCheckpoint}")

            xopt.data = df_checkpoint
            print(f"Resuming from checkpoint {loadCheckpoint}"
                 f", {n_completed_generations} completed generations")
        else:
            n_completed_generations = 0
        """
        
        if checkpoint_file:
            df_checkpoint, n_completed_generations = LoadCheckpointData(
                checkpoint_csv,
                population_size=config["ga"]["population_size"],
            )
            xopt.data = df_checkpoint
            print(f"Resuming from generator checkpoint: {checkpoint_file}")
            print(f"Estimated completed generations from CSV: {n_completed_generations}")

        else:
            n_completed_generations = 0

        
        # Loop for a !python ... launch
        for gen in trange(n_completed_generations, n_generations, desc="NSGA-II generations"):
            
            xopt.step()

            # Save cumulative checkpoint after each generation
            xopt.data.to_csv(checkpoint_csv, index=False)
        """
        #TODO : Fix the PBS Launcher sequence
        # Loop for a PBS launch
        for gen in range(n_generations):
            t0 = time.time()
            print(f"[Phase1] Starting generation {gen + 1} / {n_generations}", flush=True)
        
            xopt.step()
        
            dt = time.time() - t0
            print(f"[Phase1] Finished generation {gen + 1} / {n_generations} in {dt:.2f} s", flush=True)
        
            xopt.data.to_csv(checkpoint_csv, index=False)
        """
        # Final save
        xopt.data.to_csv(checkpoint_csv, index=False)
        

        save_ga_run_to_h5(df=xopt.data,
                          filepath=config["files"]["results_h5"],
                          variables=list(config["vocs"]["variables"].keys()),
                          objectives=list(config["vocs"]["objectives"].keys()),
                          extras=[],
                          metadata=metadataSaved,
                         )

        # Close generator log file if using output_dir
        if hasattr(xopt.generator, "close_log_file"):
            xopt.generator.close_log_file()

        print("Phase 1 optimization complete.")
        print(f"Checkpoint CSV saved to: {checkpoint_csv}")
        print(f"Final Results saved to: {config['files']['results_h5']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 1 of the hybrid GA-IFTA optimization.")
    parser.add_argument(
        "--config",
        required=True,
        type=str,
        help="Path to the Phase-1 YAML configuration file",
    )
    parser.add_argument(
        "--loadCheckpoint",
        default=False,
        type=str,
        help="Path to checkpoint CSV to resume from, or False to start fresh.",
    )

    args = parser.parse_args()

    load_checkpoint = args.loadCheckpoint
    if isinstance(load_checkpoint, str) and load_checkpoint.lower() in ("false", "none", "no", ""):
        load_checkpoint = False

    main(args.config, loadCheckpoint=load_checkpoint)