# Import libraries
import numpy as np
import pandas as pd
from sklearn.utils import resample
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle

# Load dataset
data = pd.read_csv("Rainfall.csv")

# Remove extra spaces in column names
data.columns = data.columns.str.strip()

# Drop unnecessary column
data = data.drop(columns=["day"])

# Handle missing values
data["winddirection"] = data["winddirection"].fillna(data["winddirection"].mode()[0])
data["windspeed"] = data["windspeed"].fillna(data["windspeed"].median())

# Convert target variable
data["rainfall"] = data["rainfall"].map({"yes": 1, "no": 0})

# Drop highly correlated columns
data = data.drop(columns=['maxtemp', 'temparature', 'mintemp'])

# Handle class imbalance
df_majority = data[data["rainfall"] == 1]
df_minority = data[data["rainfall"] == 0]

df_majority_downsampled = resample(
    df_majority,
    replace=False,
    n_samples=len(df_minority),
    random_state=42
)

df_downsampled = pd.concat([df_majority_downsampled, df_minority])
df_downsampled = df_downsampled.sample(frac=1, random_state=42).reset_index(drop=True)

# Split features and target
X = df_downsampled.drop(columns=["rainfall"])
y = df_downsampled["rainfall"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Random Forest Model
rf_model = RandomForestClassifier(random_state=42)

param_grid_rf = {
    "n_estimators": [50, 100, 200],
    "max_features": ["sqrt", "log2"],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

# Hyperparameter tuning
grid_search_rf = GridSearchCV(
    estimator=rf_model,
    param_grid=param_grid_rf,
    cv=5,
    n_jobs=-1,
    verbose=2
)

grid_search_rf.fit(X_train, y_train)

best_rf_model = grid_search_rf.best_estimator_

print("Best Parameters:", grid_search_rf.best_params_)

# Cross validation
cv_scores = cross_val_score(best_rf_model, X_train, y_train, cv=5)
print("Cross Validation Score:", np.mean(cv_scores))

# Test prediction
y_pred = best_rf_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Example prediction
input_data = (1015.9, 19.9, 95, 81, 0.0, 40.0, 13.7)

input_df = pd.DataFrame(
    [input_data],
    columns=['pressure', 'dewpoint', 'humidity', 'cloud', 'sunshine','winddirection', 'windspeed']
)

prediction = best_rf_model.predict(input_df)

print("Prediction:", "Rainfall" if prediction[0] == 1 else "No Rainfall")

# Save model
model_data = {
    "model": best_rf_model,
    "feature_names": X.columns.tolist()
}

with open("rainfall_prediction_model.pkl", "wb") as file:
    pickle.dump(model_data, file)

print("Model Saved Successfully")
