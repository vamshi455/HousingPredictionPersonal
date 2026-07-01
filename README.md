# Simple Housing Price Prediction with Linear Regression

This project is a beginner-friendly example of how to predict house prices using **linear regression** with one input feature: house size in square feet. Linear regression learns a straight-line relationship between an input feature and a target value, then uses that relationship to make predictions.[cite:15][cite:23]

## Project Goal

The goal is to understand the core idea behind a machine learning model using a very small and easy example. The project predicts a house price from square footage, explains the meaning of slope and intercept, and shows both a `scikit-learn` approach and a plain basic-math approach.[cite:15][cite:30][cite:33]

## Problem Statement

Given past house sales with two values — square footage and selling price — build a model that can estimate the price of a new house. In this simplified version, the relationship is modeled as a straight line.[cite:15][cite:23]

The model uses the equation:

\[
\text{Price} = w \times \text{Size} + b
\]

In this equation, `w` is the slope and `b` is the intercept. The slope represents how much the predicted house price changes when the size increases by one unit, and the intercept is the starting value of the line when size is zero.[cite:21][cite:23]

## Example Dataset

A simple training dataset can look like this:

| House Size (sq ft) | Price ($) |
|--------------------|-----------|
| 1000 | 300000 |
| 1500 | 350000 |
| 2000 | 500000 |
| 2500 | 550000 |
| 3000 | 600000 |

These examples show the general idea that larger houses tend to cost more, which is the type of pattern linear regression tries to learn from data.[cite:15][cite:33]

## Version 1: Using scikit-learn

This version uses `LinearRegression` from scikit-learn to train the model from sample data and then predict the price for a new house.[cite:30][cite:33]

```python
import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([[1000], [1500], [2000], [2500], [3000]])
y = np.array([300000, 350000, 500000, 550000, 600000])

model = LinearRegression()
model.fit(X, y)

print("Slope (w):", model.coef_[0])
print("Intercept (b):", model.intercept_)

new_house = np.array([[2200]])
predicted_price = model.predict(new_house)

print("Predicted price for 2200 sq ft house:", predicted_price[0])
```

## Version 2: Using Only Basic Math

This version uses two points to compute the slope directly, then calculates the intercept, and finally predicts the price for a new house. For a straight line, slope can be calculated from two points using rise over run.[cite:48][cite:49]

The slope formula is:

\[
w = \frac{y_2 - y_1}{x_2 - x_1}
\]

The intercept formula is:

\[
b = y_1 - wx_1
\]

Example code:

```python
x1 = 1000
y1 = 300000

x2 = 2000
y2 = 500000

w = (y2 - y1) / (x2 - x1)
b = y1 - w * x1

new_size = 2200
predicted_price = w * new_size + b

print("Slope (w):", w)
print("Intercept (b):", b)
print("Predicted price:", predicted_price)
```

Using these two points, the slope becomes 200, which means each extra square foot increases the predicted price by about $200 in this simple example. The intercept becomes 100000, so the resulting equation is `Price = 200 * Size + 100000`.[cite:21][cite:23]

## Important Concept About Slope

If all points lie exactly on one straight line, any two points on that line will give the same slope.[cite:56][cite:57]

If different pairs of points give different slope values, then the data is not perfectly linear. That is normal in real housing data, because factors like location, age, bedrooms, and lot size also affect price.[cite:15][cite:34]

In real machine learning, linear regression usually uses many data points and finds the best-fitting line by minimizing total error across the dataset instead of relying on only one pair of points.[cite:23][cite:27]

## Learning Outcomes

By completing this project, the learner should understand:

- What a feature and target variable are.[cite:15][cite:30]
- How linear regression models a relationship using a line.[cite:23][cite:33]
- How to calculate slope and intercept manually.[cite:21][cite:49]
- Why real ML models use many data points instead of only two.[cite:23][cite:27]
- How to make a simple prediction for a new house size.[cite:30][cite:33]

## Suggested Next Steps

After understanding this basic project, the next improvement is to use more features such as number of bedrooms, number of bathrooms, location, age of the house, and lot size. That turns the problem from simple linear regression into a more realistic regression task with multiple input variables.[cite:15][cite:31]
