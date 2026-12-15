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
│   ├── data.py                     data loading
│   ├── model.py                    TCN definition
│   ├── train_tcn.py                train the TCN eGeMAPS estimator
│   ├── plots.py                    figures
│   └── results/                    loss curve, test results, comparisons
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

## Data
 
We use the [Perceptual Voice Qualities Database (PVQD)](https://data.mendeley.com/datasets/9dz247gnyb/4) by P. R. Walden.
 
Audio is resampled to 16 kHz before eGeMAPS extraction with openSMILE...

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

