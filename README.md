# AISE 4010 Course Project — Group 05
**One-day-ahead forecasting of Saugeen River daily flow**

Group members: Noah Dionne, Richard Hu, Jackson Reneau, Michael Sraka

## Problem
After today's mean flow forecast tomorrow's mean flow (m³/s) of the Saugeen River at Walkerton, Ontario.
Lookback: 7 days. Horizon: 1 day. Metrics: MAE, RMSE (m³/s) and RMSE improvement over the naive baseline.

Models compared under one protocol: naive baseline, MLP, CNN, RNN, GRU, TCN, Transformer.
Finalist: **GRU** with parameters of: width 64, 2 layers, lr 3.95e-4.

## Dataset
Saugeen River daily flow, 1915-01-01 to 1979-12-31 (23,741 days), from the Monash Time Series Forecasting Archive:
https://zenodo.org/records/4656058 (CC BY 4.0). See `data/README.md`.

## Setup
```bash
pip install -r requirements.txt
```
Developed on Google Colab (Python 3.13, CPU, PyTorch 2.x).

## Run order
1. Place `saugeenday_dataset.tsf` in `data/`.
2. Open `AISE4010_Project_Group05.ipynb` and run **Run All**. Cells run top to bottom:
   Stage 1: data, split, baseline, MLP, CNN, CNN grid search 
   Stage 2: RNN, GRU, TCN, random-search HPO, model selection
   Stage 3: Transformer, finalist, single test evaluation, uncertainty, failure analysis 
   Jetson deployment notes
   Conclusion

## Expected runtime
About 40 minutes with most of it being Stage 2 and Stage 3 random searches.

## Repository contents
AISE4010_Project_Group05.ipynb : The single authoritative notebook, executed with outputs 
requirements.txt : Dependencies 
data/README.md : Dataset source, licence and placement 
models/saugeen_finalist.pt : Locked GRU finalist (TorchScript, training scaler embedded) 
JetsonDeployment/ : Jetson deployment script, weights and captured logs 

## Reproducibility
Seed 2026 for NumPy and PyTorch, chronological 60/20/20 split, scaler fit on training data only.

## Final commit
`<paste the final commit hash here after your last push>`
