"""A minimal simple linear regression implementation.

This module implements linear regression with one feature using the
closed-form least-squares solution.
"""

from __future__ import annotations


class SimpleLinearRegression:
    """Simple linear regression for one-dimensional input.

    Model form: y = intercept + slope * x
    """

    def __init__(self) -> None:
        self.slope: float | None = None
        self.intercept: float | None = None

    def fit(self, x: list[float], y: list[float]) -> "SimpleLinearRegression":
        """Fit the model using lists of x and y values."""
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        if len(x) < 2:
            raise ValueError("at least two data points are required")

        mean_x = sum(x) / len(x)
        mean_y = sum(y) / len(y)

        numerator = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
        denominator = sum((xi - mean_x) ** 2 for xi in x)

        if denominator == 0:
            raise ValueError("x values must not all be identical")

        self.slope = numerator / denominator
        self.intercept = mean_y - self.slope * mean_x
        return self

    def predict(self, x: list[float]) -> list[float]:
        """Predict y values from a list of x values."""
        if self.slope is None or self.intercept is None:
            raise ValueError("model is not fitted")
        return [self.intercept + self.slope * xi for xi in x]

    def score_r2(self, x: list[float], y: list[float]) -> float:
        """Return the coefficient of determination (R²)."""
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")

        predictions = self.predict(x)
        mean_y = sum(y) / len(y)
        ss_res = sum((yi - pi) ** 2 for yi, pi in zip(y, predictions))
        ss_tot = sum((yi - mean_y) ** 2 for yi in y)

        if ss_tot == 0:
            return 1.0

        return 1 - ss_res / ss_tot


if __name__ == "__main__":
    # Demo
    x_train = [1, 2, 3, 4, 5]
    y_train = [3, 5, 7, 9, 11]  # y = 2x + 1

    model = SimpleLinearRegression().fit(x_train, y_train)
    x_test = [6, 7, 8]
    print("Predictions:", model.predict(x_test))
