# Smartphone Activity Recognition on Unseen Participants

Does a phone's gyroscope help identify what someone is doing when the model has never seen that person's sensor data? This project compares models trained with accelerometer features alone against models that also use gyroscope features. Adding the gyroscope raised test macro-F1 from **89.36% to 94.07%**, a gain of **4.71 percentage points**.

## Dataset

The [UCI Human Activity Recognition Using Smartphones dataset](https://doi.org/10.24432/C54S4K) contains recordings from 30 volunteers wearing waist-mounted smartphones. Each example contains precomputed features from a 2.56-second sensor window and one activity label. The six activities are walking, walking upstairs, walking downstairs, sitting, standing, and lying down.

| Official split | Participants | Sensor windows |
| --- | ---: | ---: |
| Training | 21 | 7,352 |
| Test | 9 | 2,947 |

The accelerometer-only setup uses 348 features. The combined setup adds 211 gyroscope features for a total of 559. Two angle features derived from both sensors are excluded from both setups so the accelerometer-only inputs contain no gyroscope information.

## Experiment

- Explore the training data for activity balance, sensor correlations, and differences across activities and participants.
- Tune logistic regression, an RBF support vector machine, a decision tree, a random forest, and histogram gradient-boosted trees. Compare them with a baseline that predicts the most frequent activity in each training fold.
- Reuse the same five participant-grouped validation folds for every model and both feature sets. Keeping a person's windows together makes each validation fold a test on people unseen by that fold's trained model.
- Select the model family using mean validation macro-F1 averaged across both feature sets. Histogram gradient-boosted trees ranked first by this rule. Refit one model per feature set and evaluate both on the official test split.

Macro-F1 gives each activity equal weight, even when the activities have different numbers of examples.

## Results

| Histogram gradient-boosted trees | Test accuracy | Test macro-F1 |
| --- | ---: | ---: |
| Accelerometer only | 89.31% | 89.36% |
| Accelerometer + gyroscope | 94.10% | 94.07% |

Macro-F1 improved for all nine test participants. Sitting and standing had the largest activity-level F1 gains. A paired bootstrap that resampled whole participants yielded an approximate 95% confidence interval of **+2.77 to +7.01 percentage points** for the test macro-F1 gain.

These results use precomputed features from waist-mounted phones in a controlled study. Performance with other placements, devices, and populations remains to be tested.

## Repository files

| File | Contents |
| --- | --- |
| [`Smartphone_Activity_Recognition.ipynb`](Smartphone_Activity_Recognition.ipynb) | Data loading, exploratory analysis, validation, tuning, test evaluation, and saved tables and plots |
| [`project_report.pdf`](project_report.pdf) | Methods, results, confusion matrices, and discussion of limitations |
| [`README.md`](README.md) | Project overview and notebook instructions |

## Run in Google Colab

1. Download the [notebook](Smartphone_Activity_Recognition.ipynb) and open it in [Google Colab](https://colab.research.google.com/).
2. Connect to a Python 3 CPU runtime and select **Runtime → Run all**. Model tuning can take several minutes.

The notebook downloads the dataset from UCI, so an internet connection is needed. It uses NumPy, pandas, scikit-learn, Matplotlib, and seaborn. The standard Colab runtime provides these packages.
