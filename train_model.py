import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from prepare_data import CSV_PATH, FEATURES


def train_model(csv_path=CSV_PATH):
    """讀取清理後的 CSV，訓練模型並回傳測試集準確率。"""
    data = pd.read_csv(csv_path)
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data["survived"], test_size=0.2,
        stratify=data["survived"], random_state=42,
    )
    # 在切分後才學習補值規則，避免測試集資料影響模型的訓練。
    ports = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("age", SimpleImputer(strategy="median"), ["age"]),
        ("port", ports, ["embarked"]),
    ], remainder="passthrough")
    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=42)),
    ])
    model.fit(x_train, y_train)
    return model, model.score(x_test, y_test)


if __name__ == "__main__":
    if not CSV_PATH.is_file():
        raise SystemExit("找不到 titanic_clean.csv，請先執行 prepare_data.py。")
    _, accuracy = train_model()
    print(f"測試集準確率：{accuracy:.1%}")
