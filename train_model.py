import pandas as pd
import numpy as np
import joblib
import warnings
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

warnings.filterwarnings("ignore")


TARGET_NAMES = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]


def load_data(path="Obesity.csv"):
    df = pd.read_csv(path)
    print(f"Dataset: {df.shape[0]} linhas, {df.shape[1]} colunas")
    print(f"Nulos: {df.isnull().sum().sum()}")
    return df


def prepare_features(df):
    df = df.copy()

    # colunas com ruído decimal — arredonda conforme dicionário
    for col in ["FCVC", "NCP", "CH2O", "FAF", "TUE"]:
        df[col] = df[col].round().astype(int)

    # BMI como feature extra
    df["BMI"] = df["Weight"] / (df["Height"] ** 2)

    # encoding binário
    le = LabelEncoder()
    for col in ["Gender", "family_history", "FAVC", "SMOKE", "SCC"]:
        df[col] = le.fit_transform(df[col])

    # encoding ordinal pra CAEC e CALC
    ordem = {"no": 0, "Sometimes": 1, "Frequently": 2, "Always": 3}
    df["CAEC"] = df["CAEC"].map(ordem)
    df["CALC"] = df["CALC"].map(ordem)

    # one-hot pro meio de transporte
    df = pd.get_dummies(df, columns=["MTRANS"])

    df["target"] = df["Obesity"].map({n: i for i, n in enumerate(TARGET_NAMES)})
    X = df.drop(columns=["Obesity", "target"])
    y = df["target"]

    return X, y, list(X.columns)


def train(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    }

    print("\nComparando modelos (CV 5-fold):")
    best_score, best_name = 0, ""
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        print(f"  {name}: {scores.mean():.4f} +/- {scores.std():.4f}")
        if scores.mean() > best_score:
            best_score = scores.mean()
            best_name = name

    print(f"\nMelhor: {best_name}")
    best_model = models[best_name]
    best_model.fit(X_train, y_train)

    acc = accuracy_score(y_test, best_model.predict(X_test))
    print(f"Acurácia no teste: {acc:.4f}")
    print(classification_report(y_test, best_model.predict(X_test), target_names=TARGET_NAMES))

    return best_model


if __name__ == "__main__":
    df = load_data()
    X, y, feature_names = prepare_features(df)
    model = train(X, y)

    joblib.dump(model, "model.joblib")
    joblib.dump(feature_names, "feature_names.joblib")
    joblib.dump(TARGET_NAMES, "target_names.joblib")
    print("Modelo salvo!")
