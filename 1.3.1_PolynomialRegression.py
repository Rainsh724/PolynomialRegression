# Basic Code:

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = pd.read_csv("Position_Salaries.csv")

print(data.head())

X = data.iloc[:, 1:2].values
y = data.iloc[:, 2].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

degree = 6
poly_features = PolynomialFeatures(degree=degree)
X_poly = poly_features.fit_transform(X_train)

model = LinearRegression()

model.fit(X_poly, y_train)

X_test_poly = poly_features.transform(X_test)
y_pred = model.predict(X_test_poly)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f'Mean Squared Error: {mse}')
print(f'R^2 Score: {r2}')

plt.scatter(X, y, color='blue', label='Actual Data')
plt.scatter(X_test, y_pred, color='red', label='Predicted Data')
plt.title('Polynomial Regression')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.show()


# Predict a new result with polynomial regression
print(f'Polynomial Regression result : {model.predict(poly_features.fit_transform([[6.5]]))}')

