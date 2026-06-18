import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def load_data() -> pd.DataFrame:
    diabetes = load_diabetes(as_frame=True)
    data = diabetes.frame.copy()
    data.rename(columns={"target": "disease_progression"}, inplace=True)
    return data


def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return {
        "model": model.__class__.__name__,
        "rmse": np.sqrt(mean_squared_error(y_test, predictions)),
        "mae": mean_absolute_error(y_test, predictions),
        "r2": r2_score(y_test, predictions),
    }


def main() -> None:
    data = load_data()
    X = data.drop(columns=["disease_progression"])
    y = data["disease_progression"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    models = [
        LinearRegression(),
        DecisionTreeRegressor(random_state=42, max_depth=5),
        RandomForestRegressor(random_state=42, n_estimators=100, max_depth=5),
    ]

    results = [evaluate_model(model, X_train, X_test, y_train, y_test) for model in models]
    results_df = pd.DataFrame(results).set_index("model")

    print("Model comparison metrics:")
    print(results_df.to_string(float_format="{:.3f}".format))

    best_model = min(results, key=lambda r: r["rmse"])
    print(f"\nBest model by RMSE: {best_model['model']}")

    # Plot true vs predicted for the best model
    model = next(m for m in models if m.__class__.__name__ == best_model["model"])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_test, y=predictions)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red", linestyle="--")
    plt.title(f"True vs Predicted: {best_model['model']}")
    plt.xlabel("True Disease Progression")
    plt.ylabel("Predicted Disease Progression")
    plt.tight_layout()
    plt.savefig("predicted_vs_true.png")
    print("Saved visualization to predicted_vs_true.png")


if __name__ == "__main__":
    main()
