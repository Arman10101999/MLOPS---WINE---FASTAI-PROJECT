import numpy as np
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


def compute_metrics(y_true, y_pred) -> dict:
    """
    Compute regression metrics for model evaluation.

    Returns a dictionary of metric names to values.
    All values are rounded to 4 decimal places.

    Metrics explained:
    - rmse: Root Mean Squared Error. Lower is better.
            In this dataset, wine quality is 3-9, so
            rmse=0.6 means predictions are off by ~0.6 points on average.

    - mae: Mean Absolute Error. Like rmse but less sensitive to outliers.

    - r2: R-squared. How much variance the model explains.
          0 = no better than predicting the mean.
          1 = perfect predictions.
          Negative = worse than predicting the mean.

    - within_1: % of predictions within 1 quality point of actual.
                The most human-readable metric for this problem.
                A wine rated 6 predicted as 5 or 7 = correct by this metric.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))

    # within_1: most useful for stakeholders to understand
    within_1 = float(np.mean(np.abs(y_true - y_pred) <= 1.0) * 100)

    return {
        "rmse":     round(rmse, 4),
        "mae":      round(mae, 4),
        "r2":       round(r2, 4),
        "within_1": round(within_1, 2),
    }