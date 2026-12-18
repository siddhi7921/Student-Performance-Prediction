"""Student Performance Prediction script using Linear Regression."""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


def main():
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "student_data.csv")
    data = pd.read_csv(data_path)

    print("Dataset preview:")
    print(data.head())
    print("\nMissing values:")
    print(data.isnull().sum())

    X = data[["hours_studied", "attendance", "previous_score"]]
    y = data["final_result"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\nMean Squared Error:", round(mean_squared_error(y_test, y_pred), 4))
    print("R2 Score:", round(r2_score(y_test, y_pred), 4))

    sample = pd.DataFrame([[6.0, 88.0, 76.0]], columns=["hours_studied", "attendance", "previous_score"])
    print("Sample prediction (6h study, 88% attendance, 76 prev):", round(float(model.predict(sample)[0]), 2))


if __name__ == "__main__":
    main()
