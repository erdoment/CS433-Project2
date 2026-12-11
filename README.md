# Differentiable and Robust Acoustic Feature Estimation
The Extended Geneva Minimalistic Acoustic Parameter Set (eGeMAPS) is a list of 25 (LLD) parameters used to describe characteristics of a voice recording...

## Data & Pre-Processing
The dataset we use is the PVQD dataset. 

Run this command to download it...

We base our work on this dataset : https://github.com/muqiaoy/eGeMAPS_estimator [and other sources]


For our uses we resample the dataset at 16KHz in order to use the OpenSMILE software to extract the eGeMAPS.  

## eGeMAPS Prediction
In order to be used in bigger models we need features that are differentiable so that they ca integrate seamlessly with the more complex software. Unfortunately, the eGeMAPS are not differentiable so our first goal will be to try to predict the eGeMAPS of a recording using a Neural Network (either CNN or TCN). These predicted features will be differentiable and will be able to be used in more expasive scenarios. 

### CNN

### TCN 

## eGeMAPS - CAPE-V
Our second angle of approach is to focus on the links that the eGeMAPS can have with speech ratings from the CAPE-V dataset...

(What follows is a very detailed explanation, some of it will be moved to the report)

### Rater Calibration
As the different ratings are quite spread out we will start out by performing a z-standardization.

For each of the six CAPE-V criteria (Severity, Roughness, Breathiness, Strain, Pitch and Loudness), every rater scored each recording twice on a 0–100 scale. Raters 1–3 rated 296 recordings, while Rater 4 only rated a subset of 49.

We compare the raw score distributions and for each rater the difference between their score (averaged over both times) and the mean of the other raters on the same recording. This allows us to take into account the fact that raters do not rate according to the same scale.

Each rating is standardized using the mean $\mu$ and standard deviation $\sigma$ of its rater for that criterion:

$$z = \frac{x - \mu}{\sigma}$$

Since Rater 4 only rated a subset, their z-scores are relative to a different set of recordings. We therefore compute the mean $m$ and standard deviation $s$ of the z-scores of each of Raters 1–3 on the recordings rated by Rater 4, average them over the three raters, and rescale:

$$z_{4,\text{corrected}} = \bar{m} + \bar{s} \cdot z_4$$

The two ratings of each rater are averaged, and the consensus score of a recording is the mean over all raters who rated it. This is then mapped back to the 0–100 scale using the average mean and standard deviation of Raters 1–3, and clipped to that range.

The code for this part can be found [here](pvqd_ratings/src/cape_v_rater_calibration.ipynb) with the results [here](pvqd_ratings/pre_processing_results/cape_v_consensus.xlsx).

### Correlation Analysis
We would like to see the influence that eGeMAPS  

For this part contrary to the first part of our project (eGeMAPS prediction) we need the extracted values for a whole file and not the segmented parts, so we average the extracted values. This code and be The code for this part can be found [here](pvqd_ratings/src/combine_egemaps.py) found and its results The code for this part can be found [here](pvqd_ratings/pre_processing_results/egemaps_combined.xlsx).

We compute the Spearman correlation between every feature and every rating. Since this amounts to 150 tests, the p-values are corrected for the false discovery rate (FDR). The strongest correlations are the following:

| Rating | Strongest feature | Spearman r |
|---|---|---|
| Strain | `mfcc1` | -0.45 |
| Severity | `mfcc1` | -0.44 |
| Roughness | `jitterLocal` | +0.42 |
| Pitch | `mfcc1` | -0.39 |
| Breathiness | `mfcc1` | -0.38 |
| Loudness | `slope500-1500` | +0.38 |

We also find that the six ratings are strongly correlated with each other (0.68 to 0.88), so they do not describe independent voice qualities in this dataset.

As many features carry related information, we standardize them and apply a Principal Component Analysis (missing values are replaced by the feature mean). The first 4 components explain 73% of the variance. We then compute the Spearman correlation between these components and the ratings. PC3 (13% of the variance) is the most related to all six ratings (r between -0.39 and -0.51), more than PC1 (31%). It mainly contrasts the formant amplitudes with jitter, F2 bandwidth and F1 frequency.

The code for this part can be found [here](pvqd_ratings/src/egemaps_cape_v_correlation.ipynb).

### Ridge Regression 
In order to analyse how well the CAPE-V ratings can be predicted from the eGeMAPS, and which features contribute to each prediction, we fit one Ridge regression model per rating. 

The inputs are the 25 eGeMAPS features and the targets are the consensus z-scores. Speakers with a missing value are removed. The data is split into a training set (80%) and a held-out test set (20%), using the same split for all six ratings.

The features are standardized (using the training data only), and the regularization strength is chosen by 5-fold cross-validation among 50 values between 0.001 and 1000 (logarithmically spaced).

We report the performance both in 5-fold cross-validation on the training set (the regularization being selected again inside each fold) and on the test set, using MAE, RMSE, R², and Pearson and Spearman correlations. 

The performance we obtain is : 

| Rating | R² | Pearson r | Spearman r | MAE | RMSE | Alpha |
|---|---|---|---|---|---|---|
| Breathiness | 0.732 | 0.858 | 0.702 | 0.365 | 0.449 | 0.039 |
| Loudness | 0.743 | 0.866 | 0.774 | 0.389 | 0.467 | 0.091 |
| Pitch | 0.607 | 0.813 | 0.739 | 0.455 | 0.604 | 1.151 |
| Roughness | 0.658 | 0.817 | 0.632 | 0.415 | 0.508 | 3.556 |
| Severity | 0.729 | 0.855 | 0.729 | 0.402 | 0.503 | 0.655 |
| Strain | 0.642 | 0.807 | 0.638 | 0.425 | 0.554 | 3.556 |

The models explain between 61% and 74% of the variance of the ratings on the test set. Loudness, Breathiness and Severity are predicted best, and Pitch has the lowest R² and the largest errors.

Since the test set is small and comes from a single split, it is likely to be favourable, and we consider the cross-validation scores the more cautious estimate of the performance.

Our model is not at the level of state of the art techniques like VOQANet+ (https://arxiv.org/pdf/2505.21356) but are above the baseline models cited in the above-mentionned paper.

The coefficient file has one sheet per rating, with the features sorted by absolute coefficient. Since the features are standardized, the coefficients can be compared with each other, but those of strongly correlated features should be interpreted with care.

To visualize the performance of our mode we plot the predicted results when compared to the actual ratings:

![Predicted vs. Actual](./pvqd_ratings/ridge_results/predicted_vs_actual.png)

The code for this part can be found [here](pvqd_ratings/src/ridge_regression.py) with the results [here](pvqd_ratings/ridge_results/ridge_coefficients.xlsx).

### Random Forest 
To further our analysis we compare this performance... 

The code for this part can be found [here](pvqd_ratings/src/random_forest.py) with the results [here](pvqd_ratings/forest-results/forest_coefficients.xlsx).

## Conclusion
In this project we have seen the different ways that... 

