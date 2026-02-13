# Understanding Linear & Polynomial Regression Through Synthetic Data

import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error


# Generate synthetic data

np.random.seed(42)

X = np.linspace(-3, 3, 100).reshape(-1, 1)
y = X**3 + np.sin(X) + np.random.normal(0, 3, size=X.shape)

# Train-test split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Polynomial degrees to test

degrees = [1, 2, 3, 5, 9]

train_errors = []
test_errors = []

# Plot data and model fits

plt.figure(figsize=(8, 6))
plt.scatter(X, y, color="blue", alpha=0.6, label="Data points")

X_plot = np.linspace(-3, 3, 200).reshape(-1, 1)

for degree in degrees:
    poly = PolynomialFeatures(degree=degree)
    
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)
    X_plot_poly = poly.transform(X_plot)

    model = LinearRegression()
    model.fit(X_train_poly, y_train)

    # Predictions
    y_train_pred = model.predict(X_train_poly)
    y_test_pred = model.predict(X_test_poly)
    y_plot_pred = model.predict(X_plot_poly)

    # Errors
    train_errors.append(mean_squared_error(y_train, y_train_pred))
    test_errors.append(mean_squared_error(y_test, y_test_pred))

    # Plot curve
    plt.plot(X_plot, y_plot_pred, label=f"Degree {degree}")

plt.xlabel("X")
plt.ylabel("y")
plt.title("Linear & Polynomial Regression Fits")
plt.legend()
plt.show()

# Plot Training vs Testing Error

plt.figure(figsize=(8, 5))
plt.plot(degrees, train_errors, marker="o", label="Training Error")
plt.plot(degrees, test_errors, marker="o", label="Testing Error")

plt.xlabel("Polynomial Degree")
plt.ylabel("Mean Squared Error")
plt.title("Training Error vs Testing Error")
plt.legend()
plt.show()

# 5. Print errors

print("Degree | Training Error | Testing Error")
for d, tr, te in zip(degrees, train_errors, test_errors):
    print(f"{d:^6} | {tr:^14.4f} | {te:^13.4f}")
