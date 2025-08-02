import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

df = pd.read_csv("Position_Salaries.csv")
print (df.head())

x = df.iloc[:, 1:2].values
y = df.iloc[:, 2].values

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)

max_degree = 10
best_degree = 1
best_score = -np.inf

for deg in range (1, max_degree+1):
    poly_reg = PolynomialFeatures(degree=deg)
    x_poly_train = poly_reg.fit_transform(x_train)

    lin_reg_poly = LinearRegression()
    lin_reg_poly.fit(x_poly_train, y_train)

    scores = cross_val_score(lin_reg_poly, x_poly_train, y_train, cv=3, scoring='r2')
    mean_score = np.mean(scores)
    print (f'Degree {deg} - Cross-Validation R2 Score: {mean_score:.4f}')

    if mean_score > best_score:
        best_score = mean_score
        best_degree = deg

print(f'\nBest Polynomial Degree : {best_degree} With R2 : {best_score:.4f}')

final_poly_reg = PolynomialFeatures(degree=best_degree)
x_poly_train_final = final_poly_reg.fit_transform(x_train)
x_poly_test_final = final_poly_reg.transform(x_test)

final_model = LinearRegression()
final_model.fit(x_poly_train_final, y_train)

y_pred = final_model.predict(x_poly_test_final)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print (f'MSE : {mse:.2f}')
print (f'R2 : {r2:.4f}')

new_level = np.array([[6.5]])
new_level_poly = final_poly_reg.transform(new_level)
salary_pred = final_model.predict(new_level_poly)
print (f'Predicted Salary For Level 6.5 : {salary_pred[0]:,.2f}')


plt.figure(figsize=(10,6))
plt.scatter(x, y, color='red', label='Actual Data')
x_plot = np.linspace(min(x), max(x), 100).reshape(-1,1)
x_plot_poly = final_poly_reg.transform(x_plot)
plt.plot(x_plot, final_model.predict(x_plot_poly), color='blue', label=f'Polynomial Degree {best_degree}')
plt.xlabel('Level')
plt.ylabel('Salary')
plt.title('Polynomial Regression Model')
plt.legend()
plt.grid(True)
plt.show()