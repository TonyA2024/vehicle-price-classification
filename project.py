"""
Vehicle price-category classification with an SVM.

Trains and evaluates a support vector classifier on the 8-feature subset
identified by feature_search.py, using 5-fold stratified cross-validation.

Anthony Aguilar <taguilar24@georgefox.edu>
"""

import pandas as pd
import sklearn.metrics
import sklearn.model_selection
import sklearn.preprocessing
import sklearn.svm
import matplotlib.pyplot as plt
pd.set_option('display.max_columns', None)


# Load your data from file, handling any missing data or extreme outliers appropriately.
project_dataset = pd.read_csv("global_cars_enhanced.csv")
# Separate your data into parallel X and y arrays, with various measures encoded or discretized
# X includes brand, manuf year, body type, fuel type, transmission, horsepower, and efficiency score
# need to one-hot encode brand, body_type, fuel_type, and transmission
encoded_project = pd.get_dummies(project_dataset, columns=["Brand", "Body_Type", "Fuel_Type", "Transmission"])

# original X: Accuracy: 0.24, balanced: 0.24
X_original = encoded_project[['Manufacture_Year', 'Engine_CC', 'HP_per_CC', 'Horsepower', "Efficiency_Score", 'Brand_Audi',
                     'Brand_BMW', 'Brand_Ford', 'Brand_Honda', 'Brand_Hyundai', 'Brand_Kia', 'Brand_Mercedes',
                     'Brand_Nissan', 'Brand_Tesla', 'Brand_Toyota', 'Body_Type_Coupe', 'Body_Type_Hatchback',
                     'Body_Type_Pickup', 'Body_Type_SUV', 'Body_Type_Sedan', 'Fuel_Type_Diesel', 'Fuel_Type_Electric',
                     'Fuel_Type_Hybrid', 'Fuel_Type_Petrol', 'Transmission_Automatic', 'Transmission_Manual']]

X_final = encoded_project[['Brand_Kia', 'Brand_Mercedes', 'Brand_Toyota', 'Body_Type_Hatchback', 'Body_Type_Pickup',
                           'Body_Type_Sedan', 'Fuel_Type_Hybrid', 'Transmission_Automatic']]

y = project_dataset["Price_Category"]
# print(encoded_project[['Price_Category']].value_counts())

# Create at least three figures to visually describe three different aspects of your data.
# Plot 1
luxury_data = encoded_project[encoded_project['Price_Category'] == 'Luxury']
premium_data = encoded_project[encoded_project['Price_Category'] == 'Premium']
midrange_data = encoded_project[encoded_project['Price_Category'] == 'Mid-Range']
budget_data = encoded_project[encoded_project['Price_Category'] == 'Budget']
plt.scatter(luxury_data['Efficiency_Score'] ,luxury_data['Horsepower'], c='orange', label='Luxury')
plt.scatter(premium_data['Efficiency_Score'], premium_data['Horsepower'], c='Red', label='Premium')
plt.scatter(midrange_data['Efficiency_Score'], midrange_data['Horsepower'], c='Black', label='Mid-Range')
plt.scatter(budget_data['Efficiency_Score'], budget_data['Horsepower'], c='Green', label='Budget')
plt.title('Vehicle Horsepower vs Efficiency Score with Class Membership')
plt.xlabel('Efficiency Score')
plt.ylabel('Horsepower')
# placed legend box outside of plot
plt.legend(bbox_to_anchor=(1.05, 1), loc='best', borderaxespad=0.)
plt.xticks(rotation=45)
plt.tight_layout()
# plt.show()

# Plot 2
plt.figure()
# manufacturing country counts
country_counts = encoded_project['Manufacturing_Country'].value_counts()
country_counts.plot(kind='bar', edgecolor='black')
plt.title('Number of Cars by Manufacturing Country')
plt.xlabel('Manufacturing Country')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
# plt.show()


# Plot 3
# horsepower vs HP_per_CC
plt.figure()
luxury_data = encoded_project[encoded_project['Price_Category'] == 'Luxury']
premium_data = encoded_project[encoded_project['Price_Category'] == 'Premium']
midrange_data = encoded_project[encoded_project['Price_Category'] == 'Mid-Range']
budget_data = encoded_project[encoded_project['Price_Category'] == 'Budget']
plt.scatter(luxury_data['HP_per_CC'], luxury_data['Horsepower'], c='Purple', label='Luxury')
plt.scatter(premium_data['HP_per_CC'], premium_data['Horsepower'], c='red', label='Premium')
plt.scatter(midrange_data['HP_per_CC'], midrange_data['Horsepower'], c='Lime', label='Mid-Range')
plt.scatter(budget_data['HP_per_CC'], budget_data['Horsepower'], c='Pink', label='Budget')
plt.title('Horsepower vs HP per CC by Price Category')
plt.xlabel('HP per CC')
plt.ylabel('Horsepower')
plt.legend(bbox_to_anchor=(1.05, 1), loc='best')
plt.tight_layout()
# plt.show()

# Plot 4
# horsepower dist by price category
encoded_project.boxplot(column='Horsepower', by='Price_Category')
plt.title('Horsepower Distribution by Price Category')
plt.xlabel('Price Category')
plt.ylabel('Horsepower')
# plt.show()

# The exhaustive feature-subset search that produced X_final lives in
# feature_search.py -- run that separately to reproduce the selection.
# standardize your features before splitting into training and test sets, to remove the mean and scale according to the
# standard deviation. Doing so generally helps most machine learning models, and often improves prediction accuracy.
# scale data first
X = sklearn.preprocessing.StandardScaler().fit_transform(X_final)


#  Use an appropriate cross-validation technique to train and test an SVM-based classification model. Note here that
#  test sets are typically comprised of 10–20% of the dataset; in any given fold, no member of the test set for the fold
#  should exist in the training set for the fold.
skf = sklearn.model_selection.StratifiedKFold(n_splits=5, shuffle=True)

y_test_all = []
y_pred_all = []

# for each split
for i, (train_index, test_index) in enumerate(skf.split(X, y)):
    print('\n\n')
    print(f'Fold {i}: ')

    # use the train indices for this fold to slice out just the rows for the training set
    # for the y, use .iloc to indicate that we are specifying row indices, not some column name
    X_train = X[train_index]
    y_train = y.iloc[train_index]

    # same, for the test set
    X_test = X[test_index]
    y_test = y.iloc[test_index]

    # print some things to verify that it makes sense
    print(f'len(train) = {len(X_train)}, len(test) = {len(X_test)}')

    # Compute the raw and balanced accuracy for each cross-validation fold, as well as the overall raw and
    # balanced accuracy.

    model = sklearn.svm.SVC(class_weight='balanced')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = sklearn.metrics.accuracy_score(y_test, y_pred)
    balanced_accuracy = sklearn.metrics.balanced_accuracy_score(y_test, y_pred)
    print(f'Accuracy: {accuracy:.3f}')
    print(f'Balanced accuracy: {balanced_accuracy:.3f}')

    # after each fold, remember how this fold did
    y_test_all.extend(y_test)
    y_pred_all.extend(y_pred)


# outside the for each loop, after all folds are finished, compute the overall metrics
accuracy = sklearn.metrics.accuracy_score(y_test_all, y_pred_all)
balanced_accuracy = sklearn.metrics.balanced_accuracy_score(y_test_all, y_pred_all)
print(f'\n\nAll folds:')
print(f'len(test) = {len(y_test_all)}')
print(f'Accuracy: {accuracy:.3f}')
print(f'Balanced accuracy: {balanced_accuracy:.3f}')


#  Compute and plot a confusion matrix for all samples to visually depict the confusability between classes. Save
#  this figure in a separate PDF file named cm.pdf and add it to your repository.
# overall confusion matrix:
sklearn.metrics.ConfusionMatrixDisplay.from_predictions(y_test_all, y_pred_all, cmap='Blues', colorbar=None)
plt.title('All Folds')
plt.savefig("figures/cm.png", dpi=130)


# random chance for this test is better than 1/num of classes. My num of classes is 4, random chance is then 0.25, 25%
# try removing features from X to see if I can improve the accuracy and balanced accuracy