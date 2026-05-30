import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "cleaned")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

st.set_page_config(page_title="Stacking Classifier", layout="wide")

st.title("Stacking Classifier with Wine Dataset")

st.header("1. Data Ingestion")

@st.cache_data
def load_data():
    data = load_wine(as_frame=True)
    df = data.frame
    raw_path = os.path.join(RAW_DIR, "wine_dataset.csv")
    df.to_csv(raw_path, index=False)
    np.random.seed(42)
    for col in df.columns[:-1]: df.loc[df.sample(frac=0.1).index, col] = np.nan
    return df

df = load_data()

st.success("Wine Dataset Loaded Successfully")

st.dataframe(df, use_container_width=True)

st.header("2. Data Cleaning")

strategy = st.selectbox("Missing Value Strategy", ["Mean", "Median", "Most Frequent", "Drop Rows"])

df_clean = df.copy()

if strategy == "Drop Rows":
    df_clean = df_clean.dropna()
else:
    fill_map = {"Mean": "mean", "Median": "median", "Most Frequent": "most_frequent"}
    imputer = SimpleImputer(strategy=fill_map[strategy])
    cols = df_clean.select_dtypes(include=np.number).columns
    df_clean[cols] = imputer.fit_transform(df_clean[cols])

st.dataframe(df_clean, use_container_width=True)

if st.button("Save Cleaned Dataset"):
    path = os.path.join(CLEAN_DIR, "cleaned_wine_dataset.csv")
    df_clean.to_csv(path, index=False)
    st.success("Dataset Saved Successfully")

st.header("3. Load Cleaned Dataset")

files = [f for f in os.listdir(CLEAN_DIR) if "wine_dataset" in f]

if not files:
    st.warning("No cleaned dataset found")
    st.stop()

file = st.selectbox("Select Dataset", files)

data = pd.read_csv(os.path.join(CLEAN_DIR, file))

st.dataframe(data, use_container_width=True)

st.sidebar.header("Model Settings")

number_of_random_search_iterations = st.sidebar.slider("Number Of Randomized Search Iterations", 5, 50, 10)
number_of_cross_validation_folds = st.sidebar.slider("Number Of Cross Validation Folds", 2, 10, 5)
test_dataset_size = st.sidebar.slider("Test Dataset Size", 0.1, 0.5, 0.25)
random_seed = st.sidebar.slider("Random Seed", 1, 100, 42)
evaluation_metric = st.sidebar.selectbox("Evaluation Metric", ["accuracy", "f1_weighted", "precision_weighted"])

X = data.drop(columns=["target"])
y = data["target"]

scaler = StandardScaler()

X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_dataset_size, random_state=random_seed, stratify=y)

base_models = [("rf", RandomForestClassifier(random_state=random_seed)), ("gb", GradientBoostingClassifier(random_state=random_seed))]

meta_model = LogisticRegression(max_iter=1000)

stack_model = StackingClassifier(estimators=base_models, final_estimator=meta_model, cv=number_of_cross_validation_folds, n_jobs=-1)

parameter_grid = {"rf__n_estimators": [50, 100, 200], "rf__max_depth": [3, 5, 10, None], "gb__n_estimators": [50, 100, 200], "gb__learning_rate": [0.01, 0.1, 0.5]}

st.header("4. Randomized Search CV Training")

random_search = RandomizedSearchCV(estimator=stack_model, param_distributions=parameter_grid, n_iter=number_of_random_search_iterations, cv=number_of_cross_validation_folds, verbose=1, random_state=random_seed, n_jobs=-1, scoring=evaluation_metric)

random_search.fit(X_train, y_train)

model = random_search.best_estimator_

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

st.success(f"Accuracy Score: {accuracy:.2f}")

st.write("Best Hyperparameters:", random_search.best_params_)

st.write("Best Cross Validation Score:", random_search.best_score_)

st.header("Model Information")

st.subheader("Selected Model")

st.write(type(model).__name__)

st.subheader("Base Learners")

base_learner_df = pd.DataFrame({
    "Learner Name": list(model.named_estimators_.keys()),
    "Model Type": [type(est).__name__ for est in model.named_estimators_.values()]
})

st.dataframe(base_learner_df, use_container_width=True)

st.subheader("Meta Learner")

meta_learner_df = pd.DataFrame({
    "Meta Learner": [type(model.final_estimator_).__name__]
})

st.dataframe(meta_learner_df, use_container_width=True)

st.subheader("Best Parameters Found")

best_params_df = pd.DataFrame(
    list(random_search.best_params_.items()),
    columns=["Parameter", "Value"]
)

st.dataframe(best_params_df, use_container_width=True)

st.subheader("Random Forest Parameters")

rf_params_df = pd.DataFrame(
    list(model.named_estimators_["rf"].get_params().items()),
    columns=["Parameter", "Value"]
)

st.dataframe(rf_params_df, use_container_width=True)

st.subheader("Gradient Boosting Parameters")

gb_params_df = pd.DataFrame(
    list(model.named_estimators_["gb"].get_params().items()),
    columns=["Parameter", "Value"]
)

st.dataframe(gb_params_df, use_container_width=True)

st.subheader("Meta Learner Parameters")

meta_params_df = pd.DataFrame(
    list(model.final_estimator_.get_params().items()),
    columns=["Parameter", "Value"]
)

st.dataframe(meta_params_df, use_container_width=True)

st.header("5. Confusion Matrix")

confusion_matrix_result = confusion_matrix(y_test, predictions)

confusion_matrix_dataframe = pd.DataFrame(confusion_matrix_result, columns=[f"Predicted {i}" for i in range(confusion_matrix_result.shape[1])], index=[f"Actual {i}" for i in range(confusion_matrix_result.shape[0])])

st.dataframe(confusion_matrix_dataframe, use_container_width=True)

fig, ax = plt.subplots(figsize=(8, 6))

sns.heatmap(confusion_matrix_result, annot=True, fmt="d", cmap="Blues", ax=ax)

ax.set_title("Confusion Matrix Heatmap")

st.pyplot(fig)

st.header("6. Classification Report")

classification_report_result = classification_report(y_test, predictions, output_dict=True)

classification_report_dataframe = pd.DataFrame(classification_report_result).transpose()

st.dataframe(classification_report_dataframe, use_container_width=True)

st.header("7. Feature Importance")

rf_model = model.named_estimators_["rf"]

feature_importance_dataframe = pd.DataFrame({"Feature": data.drop(columns=["target"]).columns, "Importance": rf_model.feature_importances_})

feature_importance_dataframe = feature_importance_dataframe.sort_values(by="Importance", ascending=False)

fig2, ax2 = plt.subplots(figsize=(10, 6))

sns.barplot(data=feature_importance_dataframe, x="Importance", y="Feature", palette="viridis", ax=ax2)

ax2.set_title("Feature Importance")

st.pyplot(fig2)

st.dataframe(feature_importance_dataframe, use_container_width=True)

st.header("8. Save Model")

model_path = os.path.join(MODEL_DIR, "stacking_classifier.pkl")

with open(model_path, "wb") as f: pickle.dump(model, f)

st.success(f"Model Saved At: {model_path}")

st.header("9. Sample Predictions")

sample_predictions = pd.DataFrame({"Actual": y_test.values[:10], "Predicted": predictions[:10]})

st.dataframe(sample_predictions, use_container_width=True)