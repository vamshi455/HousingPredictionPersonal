"""Version 1: House price prediction using scikit-learn's LinearRegression.

Trains a simple linear regression model on house size (sq ft) -> price ($)
and predicts the price for a new house.
"""

import numpy as np
from sklearn.linear_model import LinearRegression


def train_model(X, y):
    """Fit a LinearRegression model and return it."""
    model = LinearRegression()
    model.fit(X, y)
    return model


def main():
    # Training data: house size (sq ft) and selling price ($).
    X = np.array([[1000], [1500], [2000], [2500], [3000]])
    y = np.array([300000, 350000, 500000, 550000, 600000])

    model = train_model(X, y)

    print("Slope (w):", model.coef_[0])
    print("Intercept (b):", model.intercept_)

    new_house = np.array([[2200]])
    predicted_price = model.predict(new_house)

    print("Predicted price for 2200 sq ft house:", predicted_price[0])


if __name__ == "__main__":
    main()
