"""
Exhaustive feature-subset search for the vehicle price classifier.

Evaluates every combination of 2-8 features from the one-hot encoded feature
space, scoring each with 5-fold stratified cross-validation, and reports the
best-performing subsets by balanced accuracy.

This is the search that produced the 8-feature subset used in project.py.
It is slow by design -- it is a brute-force sweep, not a heuristic.

Anthony Aguilar <taguilar24@georgefox.edu>
"""

import itertools

import pandas as pd
import sklearn.metrics
import sklearn.model_selection
import sklearn.preprocessing
import sklearn.svm

MIN_FEATURES = 2
MAX_FEATURES = 8
N_SPLITS = 5
RANDOM_STATE = 42


def load_data(path="global_cars_enhanced.csv"):
    """Load the dataset and one-hot encode its categorical columns."""
    dataset = pd.read_csv(path)
    encoded = pd.get_dummies(
        dataset,
        columns=["Brand", "Body_Type", "Fuel_Type", "Transmission"],
    )
    return encoded, dataset["Price_Category"]


def evaluate_feature_subset(selected_features, X_df, y):
    """Train and evaluate an SVM using only the selected features.

    Uses 5-fold stratified cross-validation and returns raw accuracy,
    balanced accuracy, and the pooled true/predicted labels across folds.
    """
    X_subset = X_df[list(selected_features)]

    # scale features -- SVMs are sensitive to feature magnitude
    X_scaled = sklearn.preprocessing.StandardScaler().fit_transform(X_subset)

    skf = sklearn.model_selection.StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )

    y_test_all = []
    y_pred_all = []

    for train_index, test_index in skf.split(X_scaled, y):
        model = sklearn.svm.SVC(class_weight="balanced")
        model.fit(X_scaled[train_index], y.iloc[train_index])

        y_pred_all.extend(model.predict(X_scaled[test_index]))
        y_test_all.extend(y.iloc[test_index])

    accuracy = sklearn.metrics.accuracy_score(y_test_all, y_pred_all)
    balanced = sklearn.metrics.balanced_accuracy_score(y_test_all, y_pred_all)

    return accuracy, balanced, y_test_all, y_pred_all


def main():
    encoded, y = load_data()

    feature_names = [
        "Manufacture_Year", "Engine_CC", "HP_per_CC", "Horsepower", "Efficiency_Score",
        "Brand_Audi", "Brand_BMW", "Brand_Ford", "Brand_Honda", "Brand_Hyundai",
        "Brand_Kia", "Brand_Mercedes", "Brand_Nissan", "Brand_Tesla", "Brand_Toyota",
        "Body_Type_Coupe", "Body_Type_Hatchback", "Body_Type_Pickup", "Body_Type_SUV",
        "Body_Type_Sedan", "Fuel_Type_Diesel", "Fuel_Type_Electric", "Fuel_Type_Hybrid",
        "Fuel_Type_Petrol", "Transmission_Automatic", "Transmission_Manual",
    ]

    X_df = encoded[feature_names]
    results = []

    for r in range(MIN_FEATURES, MAX_FEATURES + 1):
        print(f"\nTesting combinations of size {r}...\n")

        for combo in itertools.combinations(feature_names, r):
            accuracy, balanced, _, _ = evaluate_feature_subset(combo, X_df, y)
            results.append({
                "features": combo,
                "accuracy": accuracy,
                "balanced_accuracy": balanced,
            })

    results.sort(key=lambda row: row["balanced_accuracy"], reverse=True)

    print("\nTop 10 feature combinations:\n")
    for rank, row in enumerate(results[:10], start=1):
        print(f"{rank}. {', '.join(row['features'])}")
        print(f"   accuracy:          {row['accuracy']:.3f}")
        print(f"   balanced accuracy: {row['balanced_accuracy']:.3f}\n")


if __name__ == "__main__":
    main()
