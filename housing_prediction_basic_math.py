"""Version 2: House price prediction using only basic math.

Computes the slope from two points using rise over run, derives the
intercept, and predicts the price for a new house. This mirrors the
straight-line equation Price = w * Size + b.
"""


def compute_slope(x1, y1, x2, y2):
    """Return the slope of the line through two points."""
    return (y2 - y1) / (x2 - x1)


def compute_intercept(x1, y1, w):
    """Return the intercept given a point and a slope."""
    return y1 - w * x1


def predict(size, w, b):
    """Predict a price for a given house size."""
    return w * size + b


def main():
    # Two points from the sample dataset.
    x1, y1 = 1000, 300000
    x2, y2 = 2000, 500000

    w = compute_slope(x1, y1, x2, y2)
    b = compute_intercept(x1, y1, w)

    new_size = 2200
    predicted_price = predict(new_size, w, b)

    print("Slope (w):", w)
    print("Intercept (b):", b)
    print("Predicted price:", predicted_price)


if __name__ == "__main__":
    main()
