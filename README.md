# GeoLog-Agent: Well-Log Reconstruction Reproducibility Package

This anonymous archive accompanies the manuscript *"Harnessing Pre-trained Geological Knowledge in Large Language Models for Well-Log Reconstruction: A Knowledge-Conditioned Generative Agent"* submitted for double-blind peer review in *Measurement*.

## 1. Public Upstream Dataset (FORCE 2020)

All experiments use the public Norwegian North Sea well-log benchmark released by the Norwegian Offshore Directorate (FORCE 2020 Machine Learning Competition):

- **Permanent Data DOI (Zenodo):** https://doi.org/10.5281/zenodo.4351156
- **Official Competition Repository:** https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition

Per upstream data licensing terms, raw wireline tables are not redistributed inside this archive; download `train.csv` from the official Zenodo DOI above before executing end-to-end training.

## 2. Archive Contents

- `code/src/` — Core neural architectures (`FAC-GAN`, `MSATCN`, `Geo-Harness`, 1D U-Net, Dilated TCN, sequence baselines) and evaluation utilities.
- `code/configs/` — Training and evaluation configuration presets.
- `code/benchmark_29well/` — Nested out-of-fold 29-well cross-block leave-one-well-out (LOWO) pipeline, Stage-I structured prompt templates (`api/prepare.py`, `prompt_bank.py`), multi-prior substitution, horizon perturbation, and bootstrap evaluation scripts.
- `results_summary/` — Complete aggregated evaluation tables, well-level and 12-quadrant clustered paired bootstrap intervals, boundary-sharpness diagnostics, 18-grid petrophysical sensitivity tables, and Stage-I agreement summaries reproducing all tables and figures in the manuscript.
- `SHA256SUMS.txt` — File-level SHA-256 checksums for full integrity verification.

## 3. Environment & Quick Verification

```bash
pip install -r requirements.txt
```

Set your LLM API key via environment variable if re-running Stage-I zero-shot prompts, or run Stage-II training and evaluation directly from cached Stage-I predictions using `code/benchmark_29well/protocol.py`, `neural.py`, `trees.py`, and `route_a.py`.

## 4. License

Source code is released under the MIT License; aggregated benchmark summary tables are released under CC-BY 4.0.
