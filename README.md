# iMPACT-erosion

[Browse the notebook catalogue](NOTEBOOKS.md) or [open the interactive lesson guide](https://impact-erosion.github.io/) to launch a practice on Binder.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.13503877.svg)](https://doi.org/10.5281/zenodo.13503877)

iMPACT-erosion is a project that aims to democratise soil erosion modelling by fostering a more educational, playful and exploratory experience. It adopts a learn-by-doing approach, guiding users of varying expertise — from novices to experts — through hydrological and soil erosion modelling workflows, uncertainty analysis and decision-making under uncertainty.

The repository currently includes **31 numbered interactive Jupyter Notebooks** organised into three stages, plus reusable Python modules in `iMPACTools/` and two real-world case studies (`Case_studies/Montefrio` and `Case_studies/SantaCruz`).

## Structure

1. **iMPACT-Start (lessons 1–11)** — Climate gap filling, DEM sink filling, flow accumulation (D8/Dinf), catchment delineation, tillage erosion, RUSLE factors (R, K, LS, C/P), catchment-scale RUSLE modelling with multi-model comparisons, and D8 sediment routing from gross soil loss to net loss and outlet sediment yield.
2. **iMPACT-Test (lessons 1–10)** — Optimized soil sampling, spatial interpolation and uncertainty, observed erosion diagnostics, erosion history reconstruction, performance evaluation, joint Monte Carlo simulations, SAFE PAWN global sensitivity, calibration/equifinality and spatial validation.
3. **iMPACT-Explore (lessons 1–10)** — Synthetic catchments, scenario baselines, storm intensity and bias correction, climate and land-use transitions, mitigation under a budget, seasonal sensitivity and robust decisions (maximum regret and target attainment).
4. **iMPACTools/** — Shared Python modules supporting the interactive notebooks and Streamlit lessons.

## Local setup

Create the project environment using `environment.yml` (Python 3.10, including `safepython==0.1.1`):

```bash
conda env create -f environment.yml
conda activate iMPACT-erosion
jupyter lab
```

> `environment_iMPACT-SAFE.yml` is a legacy Python 3.7 environment kept for backward compatibility only.

For browser-based access without local installation, see the Binder links on the [interactive lesson guide](https://impact-erosion.github.io/).

## No-code Streamlit companion

[Launch the 31 interactive lessons](https://impact-erosion.streamlit.app/) or [review the lesson checks and data transfers](STREAMLIT_REVIEW.md).

An interactive, no-code companion using **Streamlit + Plotly** lives in `app/`, featuring **all 31 lessons** (`iMPACT-Start` 1–11, `iMPACT-Test` 1–10 and `iMPACT-Explore` 1–10), reusing `iMPACTools/` directly:

```bash
pip install -r requirements-streamlit.txt
streamlit run app/Home.py
```

## Running tests

Unit tests for core invariants in `iMPACTools` (mass conservation, alignment guards, variance decomposition, bounded calibration, equifinality thresholds and decision rules) live in `tests/`:

```bash
pytest
```

## Acknowledgements

This project is funded by the European Research Executive Agency (REA) under the HORIZON-MSCA-2021-PF-01 grant agreement 101062258.
