# Vehicle Price Classification

Predicting a vehicle's price category — Budget, Mid-Range, Premium, or Luxury — from its
specifications, using a support vector machine with exhaustive feature selection.

Built for CSIS 344 (Introduction to Data Science) at George Fox University.

---

## The question

Given a car's brand, body type, fuel type, transmission, engine displacement, horsepower,
and derived efficiency measures — but explicitly *not* its price — can a classifier recover
which of four price tiers it belongs to?

Four balanced classes means random guessing scores 0.25. That is the number to beat.

## Data

301 vehicles, from the [Car Price Classification dataset](https://www.kaggle.com/datasets/tatheerabbas/car-price-classification-ready-data)
on Kaggle. Each record carries:

| Type | Fields |
|---|---|
| Numerical | `Engine_CC`, `Horsepower`, `Mileage_km_per_l`, `Manufacture_Year`, `Car_Age`, `HP_per_CC`, `Efficiency_Score` |
| Categorical | `Brand`, `Body_Type`, `Fuel_Type`, `Transmission`, `Manufacturing_Country` |
| Labels | `Price_Category`, `Age_Category` |

The classes are near-balanced (Budget 78, Mid-Range 75, Premium 74, Luxury 73).

`Price_USD` is excluded from the feature set — it determines `Price_Category` directly, so
including it would leak the label. `Car_ID` is dropped as a bare identifier.

## Method

1. **One-hot encode** `Brand`, `Body_Type`, `Fuel_Type`, and `Transmission`, expanding 4
   categorical columns into 21 binary indicators for a 26-feature space.
2. **Standardize** every feature with `StandardScaler`. SVMs are sensitive to feature
   magnitude, so an unscaled `Engine_CC` in the thousands would dominate a 0/1 brand flag.
3. **Search exhaustively.** Rather than guessing which features matter, `feature_search.py`
   evaluates *every* combination of 2 to 8 features — scoring each with 5-fold stratified
   cross-validation and ranking by balanced accuracy.
4. **Evaluate** the winning subset with `SVC(class_weight='balanced')` under 5-fold
   stratified cross-validation, pooling predictions across folds.

Balanced accuracy is the headline metric throughout, and `class_weight='balanced'` keeps the
classifier from coasting on whichever class happens to be largest.

## Results

| Feature set | Balanced accuracy |
|---|---|
| Random guessing (4 classes) | 0.250 |
| All 26 encoded features | **0.257** |
| Selected 8-feature subset | **0.358** |

*(Mean across 20 cross-validation seeds. The full-feature model is statistically
indistinguishable from chance.)*

The selected subset is:

```
Brand_Kia, Brand_Mercedes, Brand_Toyota,
Body_Type_Hatchback, Body_Type_Pickup, Body_Type_Sedan,
Fuel_Type_Hybrid, Transmission_Automatic
```

![Confusion matrix](figures/cm.png)

**Two things stand out.**

First, *more features made the model worse.* All 26 features score 0.257 — chance. Cutting to
8 nearly doubles the margin over baseline. In a 301-row dataset, a 26-dimensional feature
space is sparse enough that the SVM fits noise, and the brand/body-type indicators that carry
signal get drowned by the ones that don't.

Second, **the ceiling is low, and it is the data's fault, not the model's.** Correlations
between the numerical features and actual price are essentially zero:

| Feature | Correlation with `Price_USD` |
|---|---|
| Horsepower | 0.105 |
| HP_per_CC | 0.031 |
| Car_Age | 0.006 |
| Manufacture_Year | −0.006 |
| Engine_CC | −0.001 |
| Efficiency_Score | −0.036 |
| Mileage_km_per_l | −0.036 |

A real automotive dataset would show horsepower and engine displacement pulling hard on
price. These do not. The dataset appears to be synthetically generated with price assigned
largely at random relative to the specs, which caps what *any* model can extract from it.
No amount of tuning gets past that.

## Honest limitation

The 0.358 figure is **optimistically biased**, and it is worth being explicit about why.

The 8-feature subset was chosen by maximizing balanced accuracy across roughly 1.7 million
candidate combinations, scored on the same cross-validation folds later used to report the
result. Take the maximum over that many trials and some of the winner's margin is selection
noise rather than signal.

I ran a control to size the effect: 60 randomly drawn 8-feature subsets average 0.242, with
the best of them reaching 0.316. The selected subset scores 0.344 on the same protocol —
above the best random draw, so the search did find something real. But the honest estimate
sits below the headline number.

**The correct fix is nested cross-validation** — running feature selection inside an outer
fold that never sees the selection process — which would give an unbiased estimate at the
cost of a much longer run. That is the first thing I would change.

## Exploratory figures

| | |
|---|---|
| ![Horsepower vs efficiency](figures/fig1_hp_vs_efficiency.png) | ![Country counts](figures/fig2_country_counts.png) |
| ![Horsepower vs HP per CC](figures/fig3_hp_vs_hp_per_cc.png) | ![Horsepower distribution](figures/fig4_hp_distribution.png) |

The scatter plots are the visual version of the correlation table — the four price categories
overlap almost completely in every projection, with no separable structure to find.

## Running it

```bash
pip install -r requirements.txt

python project.py         # train + evaluate on the selected 8 features (seconds)
python feature_search.py  # reproduce the exhaustive search (hours)
```

`feature_search.py` is a brute-force sweep by design. It fits an SVM five times for each of
~1.7 million feature combinations, so expect it to run for a long time.

## Files

| File | Purpose |
|---|---|
| `project.py` | Trains and evaluates the final model, writes the confusion matrix |
| `feature_search.py` | Exhaustive 2–8 feature subset search |
| `global_cars_enhanced.csv` | Dataset (301 vehicles) |
| `figures/` | Generated plots |

## What I took from it

The interesting result here was negative, and learning to report that cleanly was most of the
value. It is easy to keep tuning a model until something looks good; recognizing that the
data itself imposes a ceiling — and then measuring how much of your apparent improvement is
your own selection process flattering you — is the more useful habit.
