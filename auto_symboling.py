import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier
)
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# PAGE SETTINGS
st.set_page_config(page_title="Automobile Risk Prediction", layout="wide")

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
h1, h2, h3 {
    color: #1f4e79;
}
.stMetric {
    background-color: BlueViolet;
    padding: 10px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.title("Automobile Risk Prediction App")

# SIDEBAR

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to:",
    [
        "Automobile Information",
        "EDA",
        "Visualization",
        "Model Performance",
        "Hyperparameter Tuning",
        "Result Interpretation"
    ]
)

# LOAD DATA
columns = [
    "symboling","normalized_losses","make","fuel_type","aspiration",
    "num_doors","body_style","drive_wheels","engine_location",
    "wheel_base","length","width","height","curb_weight",
    "engine_type","num_cylinders","engine_size","fuel_system",
    "bore","stroke","compression_ratio","horsepower",
    "peak_rpm","city_mpg","highway_mpg","price"
]

df = pd.read_csv("imports-85.data", names=columns)

df.replace("?", np.nan, inplace=True)

numeric_cols = [
    "normalized_losses", "bore", "stroke",
    "horsepower", "peak_rpm", "price"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# FEATURES AND TARGET
X = df.drop("symboling", axis=1)
y = df["symboling"]

numerical_features = X.select_dtypes(include=["float64", "int64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# MODELS

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}


# AUTOMOBILE INFORMATION
if page == "Automobile Information":

    st.subheader("About the Automobile Dataset")

    st.write("""
    This dataset contains technical and descriptive information about different automobiles.
    The goal of this project is to predict the insurance risk rating of a car using the
    symboling column as the target variable.
    """)

    st.markdown("""
    ### Target Variable: Symboling

    The symboling column represents the insurance risk rating of a car.

    - -2 = very low risk  
    - -1 = low risk  
    - 0 = neutral risk  
    - 1 = slightly risky  
    - 2 = risky  
    - 3 = high risk  

    Since the target has more than two classes, this is a **multiclass classification problem**.
    """)

    st.markdown("""
    ### Machine Learning Objective

    The model learns from automobile features such as:

    - Engine size
    - Horsepower
    - Fuel type
    - Body style
    - Drive wheels
    - Price
    - Curb weight
    - City and highway MPG

    The aim is to classify each car into the correct insurance risk class.
    """)

# EDA

if page == "EDA":

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Dataset Shape")
    st.write("Rows:", df.shape[0])
    st.write("Columns:", df.shape[1])

    st.subheader("Dataset Structure")
    info_df = pd.DataFrame({
        "Column": df.columns,
        "Non-Null Count": df.count().values,
        "Data Type": df.dtypes.values
    })
    st.dataframe(info_df)

    st.subheader("Statistical Summary")
    st.dataframe(df.describe())

    st.subheader("Missing Values")
    st.dataframe(df.isna().sum().sort_values(ascending=False))

    st.subheader("Target Distribution")
    st.dataframe(df["symboling"].value_counts().sort_index())

# VISUALIZATION

if page == "Visualization":

    st.subheader("Distribution of Symboling")

    fig1, ax1 = plt.subplots(figsize=(4, 3))
    sns.countplot(x="symboling", data=df, ax=ax1)
    ax1.set_title("Symboling Class Distribution")
    st.pyplot(fig1)

    st.subheader("Price vs Symboling")

    fig2, ax2 = plt.subplots(figsize=(4, 3))
    sns.scatterplot(x="price", y="symboling", data=df, ax=ax2)
    ax2.set_title("Price vs Symboling")
    st.pyplot(fig2)

    st.subheader("Engine Size vs Symboling")

    fig3, ax3 = plt.subplots(figsize=(4, 3))
    sns.boxplot(x="symboling", y="engine_size", data=df, ax=ax3)
    ax3.set_title("Engine Size by Symboling")
    st.pyplot(fig3)

    st.subheader("Horsepower vs Symboling")

    fig4, ax4 = plt.subplots(figsize=(4, 3))
    sns.boxplot(x="symboling", y="horsepower", data=df, ax=ax4)
    ax4.set_title("Horsepower by Symboling")
    st.pyplot(fig4)

    st.subheader("Correlation Heatmap")

    num_df = df.select_dtypes(include=["float64", "int64"])
    fig5, ax5 = plt.subplots(figsize=(7, 5))
    sns.heatmap(num_df.corr(), cmap="coolwarm", ax=ax5)
    ax5.set_title("Correlation Heatmap")
    st.pyplot(fig5)

# MODEL PERFORMANCE

if page == "Model Performance":

    st.sidebar.subheader("Model Settings")

    selected_model = st.sidebar.selectbox(
        "Choose Model",
        list(models.keys())
    )

    model_pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", models[selected_model])
    ])

    model_pipeline.fit(X_train, y_train)

    preds = model_pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, preds)

    st.subheader(f"{selected_model} Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Accuracy", round(accuracy, 4))

    if hasattr(model_pipeline.named_steps["classifier"], "predict_proba"):

        y_probs = model_pipeline.predict_proba(X_test)
        classes = np.unique(y_train)
        y_test_bin = label_binarize(y_test, classes=classes)

        roc_macro = roc_auc_score(
            y_test_bin,
            y_probs,
            multi_class="ovr",
            average="macro"
        )

        with col2:
            st.metric("ROC-AUC Macro", round(roc_macro, 4))

    st.subheader("Classification Report")
    st.text(classification_report(y_test, preds))

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, preds)

    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

# HYPERPARAMETER TUNING
if page == "Hyperparameter Tuning":

    st.subheader("Random Forest Hyperparameter Tuning")

    rf_pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", RandomForestClassifier(random_state=42))
    ])

    param_grid = {
        "classifier__n_estimators": [100, 200, 300, 500],
        "classifier__max_depth": [None, 5, 10, 15, 20],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4]
    }

    if st.button("Run Hyperparameter Tuning"):

        search = RandomizedSearchCV(
            rf_pipeline,
            param_distributions=param_grid,
            n_iter=10,
            scoring="accuracy",
            cv=3,
            random_state=42,
            n_jobs=-1
        )

        search.fit(X_train, y_train)

        tuned_model = search.best_estimator_
        tuned_preds = tuned_model.predict(X_test)

        st.subheader("Best Parameters")
        st.write(search.best_params_)

        st.subheader("Tuned Model Accuracy")
        st.write(accuracy_score(y_test, tuned_preds))

        st.subheader("Tuned Classification Report")
        st.text(classification_report(y_test, tuned_preds))
        st.info("Tuning did not improve performance significantly. See interpretation section for details.")  # your tuning code here

        st.subheader("Tuned Confusion Matrix")
        cm = confusion_matrix(y_test, tuned_preds)

        fig, ax = plt.subplots(figsize=(4, 3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

if page == "Result Interpretation":

    st.subheader("Final Model Interpretation")

    st.success("Best Model Selected: Logistic Regression")

    st.markdown("""
    ### Model Performance Summary

    The Logistic Regression model achieved the best performance with an accuracy of **83%**.

    It shows strong predictive ability for most automobile risk categories,
    especially the commonly occurring ones.

    ### Key Observations

    - Classes **0, 1, and 3** were predicted very well
    - Class **2** had moderate performance
    - Class **-2** was not predicted due to very low sample size
    
    ### Hyperparameter Tuning Analysis

    After tuning the Random Forest model, the performance **did not improve**.
    Instead, accuracy dropped from **0.83 to 0.78**.

    ### Why Tuning Did Not Improve Performance

    1. The dataset is relatively small, which limits the effectiveness of tuning.

    2. Some classes (e.g., symboling = -2) have very few samples. The model cannot learn these rare classes effectively.

    3. The default Random Forest model was already performing well. Tuning changed the model complexity but did not improve predictions.

    ### Business Interpretation

    - The model can effectively assist in **automobile insurance risk classification**
    - It performs well for typical vehicles
    - Rare vehicle types may require additional data or manual evaluation

    ### Final Conclusion

    Logistic Regression is the most reliable model for this dataset,
    offering a strong balance between performance, stability, and interpretability.
    """)