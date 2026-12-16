# Differentiable and Robust Acoustic Feature Estimation
The extended Geneva Minimalistic Acoustic Parameter Set (eGeMAPS) describes a voice recording with 25 low-level descriptors (LLDs) or 88 functionals. We work on two questions:

1. Can a neural network (CNN or TCN) approximate the eGeMAPS LLDs, giving a differentiable version usable inside larger models?
2. How well do eGeMAPS features predict CAPE-V voice quality ratings?

## Repository layout
 
```
CS433-Project2/
├── audio_normalization/
│   └── resample.py                 resample the audio to 16 kHz
├── openSMILE_prediction/
│   ├── openSMILE_prediction.py     eGeMAPS features with openSMILE
│   └── compare_opensmile.py        compare eGeMAPS outputs
├── CNN_prediction/
│   ├── model.py                    network definitions
│   ├── autoencoder.py              autoencoder
│   ├── train_autoencoder.py        train the autoencoder
│   └── train_cnn.py                train the CNN eGeMAPS estimator
├── TCN/
│   ├── data.py                     PVQD and VoiceBank loading, same split as the CNN
│   ├── model.py                    TCN definition, training loop, evaluation
│   ├── train_tcn.py                train or evaluate one TCN
│   ├── compare.py                  comparison table and plots across runs
│   ├── plots.py                    figures
│   └── results/                    logs, metrics and plots for each run
├── pvqd_ratings/                   CAPE-V analysis
│   ├── src/                        calibration, feature combination, models
│   ├── pre_processing_results/     consensus ratings, combined features
│   ├── ridge_results/              Ridge on 25 LLDs
│   ├── ridge_results_functionals/  Ridge on 88 functionals
│   ├── forest_results/             Random Forest
│   └── svr_results/                SVR
├── config.yaml                     paths used by the scripts
├── paths.py                        path handling
├── utils.py                        shared helper functions
└── README.md
```
## Setup
 
Set the data locations under `paths:` in `config.yaml`...

The TCN reads `resampled_audio`, `opensmile_feature_prediction_path` and `demographics_path`. The VoiceBank run needs four more keys under `paths:`:

```yaml
  voicebank_train_audio: "/path/to/voicebank/train/audio/"  # 16 kHz wav
  voicebank_train_lld:   "/path/to/voicebank/train/lld/"    # <stem>_opensmile_extract.csv
  voicebank_test_audio:  "/path/to/voicebank/test/audio/"
  voicebank_test_lld:    "/path/to/voicebank/test/lld/"
```

The TCN results were produced with Python 3.12, torch 2.15.0, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, soundfile 0.14.0, pyyaml 6.0.3, tqdm 4.70.1, matplotlib 3.11.2, openpyxl 3.1.5 and opensmile 2.6.0.

## Data
 
We use the [Perceptual Voice Qualities Database (PVQD)](https://data.mendeley.com/datasets/9dz247gnyb/4) by P. R. Walden.
 
Audio is resampled to 16 kHz before eGeMAPS extraction with openSMILE...

The TCN is also trained on the clean speech of [VoiceBank-DEMAND](https://doi.org/10.7488/ds/2117) (C. Valentini-Botinhao, 2017): the 28-speaker clean training set (11,572 files) and the clean test set (824 files). The files are 48 kHz. To prepare them, run steps 1 and 2 below with `original_audio`, `resampled_audio` and `opensmile_feature_prediction_path` pointed at the VoiceBank folders.

## Reproducing the results

Run from the repository root, in this order.

General :

| Step | Script | Output |
|---|---|---|
| 1. Resample to 16 kHz | [resample.py](audio_normalization/resample.py) | `resampled/` |
| 2. Extract eGeMAPS LLDs | [openSMILE_prediction.py](openSMILE_prediction/openSMILE_prediction.py) | LLDs |

eGeMAPS Estimation :

Choosing your options:

Running [run_cnn.py](CNN_prediction/run_cnn.py) can be done using three different boolean options:
|Option | Description |
|---|---|
| `--train` | Trains the model on the data given at the path specified in the config.yaml file |
| `--vae` | Use a variational autoencoder whose weights are specified in the config.yaml file|
| `--freqnet` | Uses the frequency net model instead of the general one |

To run the variational autoencoder (VAE), you can call [run_VAE.py](CNN_prediction/run_VAE.py) with one possible flag:
|Option | Description |
|---|---|
| `--train` | Trains the VAE on the data given at the path specified in the config.yaml file |

In all cases, the output will be printed in your terminal with the errors per feature and the mean error using both MAE and MSE loss.

TCN (`balanced` is the "Mixed" split of the report):

| Command | Trains on | Row in the report |
|---|---|---|
| `python TCN/train_tcn.py healthy` | PVQD healthy split | TCN (STFT), Healthy |
| `python TCN/train_tcn.py balanced` | PVQD mixed split | TCN (STFT), Mixed |
| `python TCN/train_tcn.py balanced --conv` | PVQD mixed split, learned Conv1d front end | TCN (Conv1d) |
| `python TCN/train_tcn.py voicebank` | VoiceBank, tested on both PVQD test sets | TCN (STFT, VoiceBank) |
| `python TCN/compare.py` | nothing, run it last | per-feature table and comparison plots |

Each run saves `TCN/tcn_<name>_weights.pt` and writes `<name>_metrics.json` and plots to [TCN/results/](TCN/results/). Add `--eval` to test saved weights without training. The per-feature and per-group numbers are printed; the logs in `TCN/results/` were saved with:

```
python TCN/train_tcn.py healthy | tee TCN/results/healthy_log.txt
```

The seed is fixed to 42. Training stops early (patience 10, at most 300 epochs).

eGeMAPS - CAPE-V:
| Step | Script | Output |
|---|---|---|
| 1. Extract eGeMAPS Functionals | [openSMILE_prediction_functionals.py](openSMILE_prediction/openSMILE_prediction_functionals.py) | Functionals |
| 2. Calibrate raters | [cape_v_rater_calibration.ipynb](pvqd_ratings/src/cape_v_rater_calibration.ipynb) | [cape_v_consensus.xlsx](pvqd_ratings/pre_processing_results/cape_v_consensus.xlsx) |
| 3. Average LLDs | [combine_egemaps.py](pvqd_ratings/src/combine_egemaps.py) | [egemaps_combined.xlsx](pvqd_ratings/pre_processing_results/egemaps_combined.xlsx) |
| 4. Average functionals | [combine_egemaps_functionals.py](pvqd_ratings/src/combine_egemaps_functionals.py) | [egemaps_combined_functionals.xlsx](pvqd_ratings/pre_processing_results/egemaps_combined_functionals.xlsx) |
| 5. Correlation and PCA | [egemaps_cape_v_correlation.ipynb](pvqd_ratings/src/egemaps_cape_v_correlation.ipynb) | shown in the notebook |
| 6. Ridge, 25 LLDs | [ridge_regression.py](pvqd_ratings/src/ridge_regression.py) | [ridge_coefficients.xlsx](pvqd_ratings/ridge_results/ridge_coefficients.xlsx) |
| 7. Random Forest | [random_forest.py](pvqd_ratings/src/random_forest.py) | [forest_feature_importances.xlsx](pvqd_ratings/forest_results/forest_feature_importances.xlsx) |
| 8. SVR | [svr.py](pvqd_ratings/src/svr.py) | [svr_feature_importances.xlsx](pvqd_ratings/svr_results/svr_feature_importances.xlsx) |
| 9. Ridge, 88 functionals | [ridge_regression_functionals.py](pvqd_ratings/src/ridge_regression_functionals.py) | [ridge_coefficients.xlsx](pvqd_ratings/ridge_results_functionals/ridge_coefficients.xlsx) |

...

