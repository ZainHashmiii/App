# FinSight AI - evaluation report

Data: 739 synthetic transactions, May 2025 - Oct 2026. All numbers are reproducible with `python scripts/evaluate.py`.

## 1. Transaction categoriser

| Model                   |   Accuracy |   Macro F1 |   Weighted F1 |   CV time (s) |
|:------------------------|-----------:|-----------:|--------------:|--------------:|
| Linear SVM (calibrated) |     0.9824 |     0.9819 |        0.9825 |        0.8708 |
| Logistic Regression     |     0.9824 |     0.9814 |        0.9825 |        0.6735 |
| Complement Naive Bayes  |     0.9743 |     0.9707 |        0.9759 |        0.2022 |

Held-out (25%, n=185): accuracy **98.4%**, macro-F1 **0.980**.  
Auto-accepting predictions with confidence >= 60% covers **96.8%** of transactions at **100.0%** accuracy; the rest go to the review queue.

![confusion](confusion_matrix.png)

### Ablation: does each ingredient help?

| Model inputs                         |   Random-split accuracy |   Unseen-merchant accuracy |
|:-------------------------------------|------------------------:|---------------------------:|
| Text only (TF-IDF)                   |                   0.978 |                      0.234 |
| + generic-word lexicon               |                   0.978 |                      0.575 |
| + lexicon + amount sign/size (final) |                   0.978 |                      0.667 |

### Stress test: merchants never seen in training (group cross-validation)

Accuracy **67.9%** overall. Auto-accepting confidence >= 60% covers **78.6%** of transactions at **74.5%** accuracy; **21.4%** go to the human review queue. Calibration error (ECE): held-out 0.088, unseen merchants 0.061.

| confidence bin   |   transactions |   mean confidence |   actual accuracy |
|:-----------------|---------------:|------------------:|------------------:|
| 0%-40%           |             46 |             0.31  |             0.283 |
| 40%-60%          |            112 |             0.499 |             0.5   |
| 60%-80%          |            180 |             0.717 |             0.506 |
| 80%-95%          |            401 |             0.866 |             0.853 |

## 2. Anomaly detection (20 injected anomalies per dataset)

|   precision |   recall |    f1 |   tp |   fp |   fn |   seed |
|------------:|---------:|------:|-----:|-----:|-----:|-------:|
|       0.941 |     0.8  | 0.865 |   16 |    1 |    4 |     42 |
|       1     |     0.95 | 0.974 |   19 |    0 |    1 |      1 |
|       0.905 |     0.95 | 0.927 |   19 |    2 |    1 |      2 |
|       0.909 |     1    | 0.952 |   20 |    2 |    0 |      3 |
|       0.952 |     1    | 0.976 |   20 |    1 |    0 |      4 |

Mean precision **94.1%**, mean recall **94.0%**, mean F1 **0.939**.

## 3. Forecasting (rolling-origin backtest, last 6 months)

| Model                         |   wMAPE % |   MAE / category (PKR) |   Total-spend error % |   Bias % |
|:------------------------------|----------:|-----------------------:|----------------------:|---------:|
| Seasonal blend                |      39   |                 5653   |                  16   |     -1.4 |
| Exponential smoothing         |      39.9 |                 5775.9 |                  13.4 |     -1   |
| Ensemble (SES+Ridge+GBR)      |      41.9 |                 6064.5 |                  17.3 |      0.7 |
| Moving average (3m)           |      42.8 |                 6197.9 |                  15.4 |     -3.2 |
| Gradient boosting (pooled ML) |      46   |                 6656   |                  22.9 |     -0.4 |
| Ridge (pooled ML)             |      47.5 |                 6882.3 |                  21.9 |      3.6 |
| Naive (last month)            |      48.6 |                 7033.8 |                  15   |     -1.9 |

Winner: **Seasonal blend**. Weighted MAPE across categories 39.0% versus 48.6% for the naive baseline; total-spend error 16.0%.
Category-level error is high because several categories are lumpy by nature (fuel, semester fees); total-spend error is the more useful headline.

## Caveats

- The data is synthetic, so scores show the engineering works, not how it will do on every real bank statement.
- Brand-only merchant names the model has never seen (no generic words, no telling amount) are still hard: that is what the review queue and the correction memory are for.
- Anomalies are injected by the generator; real fraud is more varied.
- Forecasts use ~17 months of history, so intervals are wide by design.