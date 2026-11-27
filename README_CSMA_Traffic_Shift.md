# CSMA Traffic Shift — Reproducibility Repository

This repository contains Python code for a slotted shared-medium Ethernet (hub) simulation with binary exponential backoff, together with experiment scripts used to study traffic shifts, fairness, capture effects, and forecasting.

## Repository contents

- `sim.py` — core discrete-time simulation.
- `exp1_sweep.py`, `exp2_fairness.py` — load-sweep and fairness experiments.
- `exp5_capture_realism.py`, `exp7_capture_isolation.py` — capture and realism controls.
- `exp6_forecast_seq.py`, `exp10_strict_robust.py` — sequence-forecasting and robustness analyses.
- Other `exp*.py` and `figs*.py` files — additional experiment and figure-generation scripts.

## Model scope

The simulator represents multiple stations sharing one collision domain. Time is slotted; frame transmission occupies a configurable number of slots; stations maintain FIFO queues; and colliding stations use a binary-exponential-backoff rule. The implementation and parameter defaults are documented in the source code, especially `sim.py`.

This is a simulation study. The presence of Bellcore trace files in the companion source repository does not, by itself, mean that the simulator directly replays raw traces or that the traces contain station identities, queue states, or ground-truth congestion labels. Any trace-derived labels or replay transformations must be described separately and explicitly.

## Software

The core simulator and several experiment scripts use Python and NumPy. Some forecasting and plotting scripts additionally import scikit-learn, TensorFlow, and Matplotlib. No pinned environment or requirements file is currently provided.

Example setup:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy
```

For scripts that require them, install additional packages:

```bash
python -m pip install scikit-learn matplotlib tensorflow
```

## Running the core simulation

From the repository root:

```bash
python sim.py
```

Example experiment entry points:

```bash
python exp1_sweep.py
python exp2_fairness.py
python exp5_capture_realism.py
python exp7_capture_isolation.py
```

Check each script before running it for its parameters, seed range, expected input files, and output filename. Some scripts are computationally intensive and may use multiprocessing.

## Important input and reproducibility note

Not every generated input or output required by every analysis is currently included in this repository. In particular, forecasting scripts such as `exp6_forecast_seq.py` and `exp10_strict_robust.py` expect generated time-series JSON files (for example, `series.json` or `series_<tag>.json`). Those files must be generated or supplied before those analyses can run. Figure scripts may also expect previously generated JSON results.

Accordingly, this repository currently provides source code, not a complete one-command reproduction package for every table and figure. Do not interpret the presence of scripts as evidence that all reported numerical results are independently reproducible from this repository alone.

## Bellcore trace files

The four Bellcore compressed trace files are maintained in the original companion repository:

https://github.com/nadiahammad-dotcom/CSMA-Traffic-Shift

The present fork does not duplicate those raw files. Consult the Internet Traffic Archive for provenance and applicable terms: https://ita.ee.lbl.gov/html/contrib/BC.html.

## Suggested reproducibility workflow

1. Create an isolated Python environment and install the dependencies for the selected script.
2. Read the script's constants and expected inputs before execution.
3. Generate the required simulation series and intermediate JSON files.
4. Run the target experiment script.
5. Preserve generated JSON outputs, random seeds, software versions, and command history alongside reported results.
6. Compare regenerated outputs with the manuscript's reported tables and figures; document any deviations.

## Citation

If you use this code, cite the associated manuscript and identify the exact repository version or commit used. Add the final bibliographic citation here once publication details are confirmed.

## Current limitations

- No pinned dependency versions or environment lockfile.
- Some analysis scripts require intermediate series/results files that are not included here.
- The repository does not currently contain a complete archive of all generated numerical outputs.
- Raw Bellcore traces are linked from the original repository rather than duplicated in this fork.
