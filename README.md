# KNN vs Feed Forward

Hotel booking cancellation prediction with two classifiers implemented from scratch in NumPy: K-nearest neighbours (instance-based) and a single-neuron feed forward network.

**Author:** Abdellah Shafi

Both models perform almost equally on the test set (F1 0.57 and 0.58). In the ablation study, feature scaling and class balancing affected F1 more than the choice of model.

## Results

Test set of 1,200 bookings, evaluated once after all settings were fixed. For this evaluation, the models were trained on all 4,800 training and validation bookings. The positive class is "cancelled".

| Model | Accuracy | Precision | Recall | F1 | F1 (kept) |
|---|---|---|---|---|---|
| KNN (K = 21, Euclidean) | 0.703 | 0.493 | 0.679 | 0.571 | 0.773 |
| Neuron (softsign, learning rate 0.1, 1,000 epochs) | 0.709 | 0.500 | 0.679 | 0.576 | 0.779 |
| Baseline: always kept | 0.709 | 0.000 | 0.000 | 0.000 | 0.830 |
| Baseline: always cancelled | 0.291 | 0.291 | 1.000 | 0.451 | 0.000 |

| Confusion matrix | True positives | False positives | False negatives | True negatives |
|---|---|---|---|---|
| KNN | 237 | 244 | 112 | 607 |
| Neuron | 237 | 237 | 112 | 614 |

F1 is the main metric because the classes are imbalanced: always predicting "kept" is at least as accurate as both models (0.709) but detects no cancellations.

## Usage

Requires Python 3 and NumPy (tested with Python 3.12 and NumPy 2.6). Run all commands from the project root.

```bash
pip install -r requirements.txt

python src/2_tune_knn.py             # K and distance search
python src/3_gradient_check.py       # numerical check of the gradients
python src/4_tune_neuron.py          # activation, learning rate and epoch search
python src/5_ablation_study.py       # ablation study
python src/6_compare_activations.py  # activation comparison with fixed weights
python src/7_error_analysis.py       # analysis of the errors
python src/8_final_test.py           # test set evaluation
```

The numbers give the intended order, but each script also runs on its own. Together they take about a minute.

The selected settings are stored in `src/chosen_models.py`. The original dataset ([hotels.csv](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11)) and the prepared data are both included in `data/`. To rebuild the prepared data, run `src/1_make_dataset.py`.

## Project structure

```
data/       original dataset (hotels.csv) and prepared bookings: training and validation, test
results/    tuning, ablation and test scores
src/        models (knn.py, neuron.py, activations.py), data preparation (data.py),
            metrics (metrics.py) and the scripts above
```

## Data

The project uses a random sample of 6,000 bookings from the Hotel Booking Demand dataset [1], which covers two hotels in Portugal between 2015 and 2017. 29% of the sampled bookings were cancelled.

| Split | Bookings | Purpose |
|---|---|---|
| Training | 3,600 | Fitting the models and the preprocessing |
| Validation | 1,200 | Selecting settings |
| Test | 1,200 | Final evaluation |

Splits are stratified by outcome. The sample and test set use seed 123, tuning and error analysis use seed 0, and the ablation study uses seeds 0 to 4.

**Cleaning**
- Columns that reveal the outcome were removed, including reservation status, assigned room, parking requests and country.
- Missing values in `children` (4 rows) were set to 0.
- Duplicate bookings were removed. This leaves 83,162 of the 119,390 rows and lowers the cancellation rate from 37% to 28%.
- Invalid bookings were removed: no guests, a negative price, or an extreme price (5,400 per night).

**Preprocessing**
- The models use 22 columns: 12 numeric and 10 categorical. Arrival year, week number and day of month are not used.
- Numeric features are standardized with the training mean and standard deviation.
- Categorical features are one-hot encoded. Values found in under 1% of training bookings share one column, which reduces the features from 312 to 73.
- Bookings are weighted by class, so both classes contribute equally.

## Models

**K-nearest neighbours.** Supports Euclidean and Manhattan distance with class-weighted voting. Ties are resolved by the nearest neighbour.

**Single neuron.** A feed forward network with one output unit and no hidden layer, trained with full-batch gradient descent on a class-weighted squared error.
- It supports seven activations: step, linear, sigmoid, tanh, ReLU, leaky ReLU and softsign.
- The decision threshold is halfway between the two target outputs of each activation.
- Step has a derivative of zero, so it is trained with the perceptron rule.
- For the other six, the gradients match numerical estimates to a relative difference below 1e-7.

## Model selection

Settings were selected by grid search: every combination was tried, and the one with the highest validation F1 was kept.

**KNN:** 10 values of K with 2 distances. Selected: K = 21, Euclidean.

| K | 1 | 5 | 15 | 21 | 31 | 51 | 101 |
|---|---|---|---|---|---|---|---|
| Euclidean | 0.520 | 0.533 | 0.556 | **0.567** | 0.551 | 0.558 | 0.554 |
| Manhattan | 0.505 | 0.510 | 0.563 | 0.553 | 0.559 | 0.549 | 0.536 |
| Euclidean (training) | 1.000 | 0.673 | 0.623 | 0.608 | 0.601 | 0.590 | 0.564 |

KNN overfits at small K. The difference between the two distances is negligible.

**Neuron:** 7 activations, 4 learning rates and 3 epoch counts. Selected: softsign, learning rate 0.1, 1,000 epochs (training F1 0.616). With these settings, the training cost falls from 0.50 to 0.37.

| Step | Leaky ReLU | Linear | ReLU | Tanh | Sigmoid | Softsign |
|---|---|---|---|---|---|---|
| 0.526 | 0.569 | 0.571 | 0.571 | 0.578 | 0.578 | **0.581** |

Step performs worst, and the other six are close. With identical weights and matching thresholds, all seven activations make the same decisions, so the differences come from training.

## Ablation study

Each row removes one preprocessing step. Scores are validation averages over 5 random splits.

| | KNN F1 | KNN recall | Neuron F1 | Neuron recall |
|---|---|---|---|---|
| Full preprocessing | 0.569 | 0.701 | 0.600 | 0.709 |
| Without standardization | 0.483 | 0.617 | 0.452 | 0.998 |
| Without class balancing | 0.498 | 0.410 | 0.543 | 0.443 |
| Without grouping rare values | 0.566 | 0.713 | 0.599 | 0.711 |

- Without standardization, the neuron's scores become so large that softsign is almost flat. Training stalls, and nearly every booking is predicted as cancelled.
- Grouping rare values does not change F1, but it removes 239 features.

## Error analysis

Errors on the 1,200 validation bookings, so the test set stays unused.

| | Errors | Error rate | False positives | False negatives |
|---|---|---|---|---|
| KNN | 371 | 30.9% | 265 | 106 |
| Neuron | 341 | 28.4% | 228 | 113 |

- Both models make at least twice as many false positives as false negatives. Class weighting contributes to this, because it makes the models predict "cancelled" more often: without it, recall falls sharply (see the ablation study).
- Both models misclassify the same 251 bookings. Since two very different models share many errors, the available features are a likely limit.

## Limitations

- KNN compares each new booking with every stored one, so prediction slows down as the data grows.
- A single neuron can only learn a linear decision boundary.
- Settings were selected on a single validation split, and 1,000 was the highest number of epochs in the search.
- In the ablation study, both models were retrained for each version with the same settings. Without standardization, a smaller learning rate might reduce the neuron's loss in F1.
- The data covers two hotels in one country.

## Reference

[1] N. Antonio, A. de Almeida and L. Nunes, "Hotel booking demand datasets", *Data in Brief*, 2019. [doi.org/10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
