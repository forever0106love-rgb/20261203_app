from pathlib import Path

CSV_PATH = Path(__file__).with_name("titanic_clean.csv")
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
SEX_CODES = {"male": 0, "female": 1}
PORT_CODES = {"S": 0, "C": 1, "Q": 2}


def prepare_data():
    """載入 seaborn 的鐵達尼號資料，清理後輸出 CSV。"""
    import seaborn as sns

    raw = sns.load_dataset("titanic", cache=False)
    # 只使用登船時可取得的欄位，排除與生存結果重複的 alive 欄位。
    clean = raw.loc[:, [*FEATURES, "survived"]].copy()
    clean["sex"] = clean["sex"].map(SEX_CODES)
    clean["embarked"] = clean["embarked"].map(PORT_CODES)
    # 移除缺少目標或必要欄位的列，年齡與港口留給訓練流程補值。
    clean = clean.dropna(subset=["pclass", "sex", "sibsp", "parch", "fare", "survived"])
    clean["embarked"] = clean["embarked"].astype("Int64")
    clean.to_csv(CSV_PATH, index=False)
    return len(clean)


if __name__ == "__main__":
    print(f"已輸出 {prepare_data()} 筆乘客資料至 {CSV_PATH}")
