import pandas as pd
import streamlit as st

from prepare_data import CSV_PATH, FEATURES, PORT_CODES, SEX_CODES
from train_model import train_model


@st.cache_resource
def load_model(csv_modified_ns):
    # Streamlit 重新執行頁面時重用模型。CSV 更新後會重新訓練。
    return train_model()


st.set_page_config(page_title="鐵達尼號生存預測", page_icon="🚢")
st.title("鐵達尼號生存預測")
st.write("輸入乘客的登船資料，查看隨機森林模型估計的生存機率。")

if not CSV_PATH.is_file():
    st.error("找不到 titanic_clean.csv。請先執行 `python prepare_data.py` 產生資料。")
    st.stop()

model, accuracy = load_model(CSV_PATH.stat().st_mtime_ns)

with st.form("passenger"):
    st.subheader("乘客資料")
    left, right = st.columns(2)
    with left:
        pclass = st.selectbox("艙等", [1, 2, 3], format_func=lambda value: f"第 {value} 等艙")
        sex = st.selectbox("性別", ["male", "female"], format_func={"male": "男", "female": "女"}.get)
        age = st.number_input("年齡（歲）", min_value=0.0, max_value=120.0, value=30.0, step=0.5)
        fare = st.number_input("票價（英鎊）", min_value=0.0, value=32.0, step=0.5)
    with right:
        port_names = {"S": "南安普敦（S）", "C": "瑟堡（C）", "Q": "皇后鎮（Q）"}
        embarked = st.selectbox("登船港口", list(PORT_CODES), format_func=port_names.get)
        sibsp = st.number_input("同行的兄弟姊妹及配偶人數", min_value=0, value=0, step=1)
        parch = st.number_input("同行的父母及子女人數", min_value=0, value=0, step=1)
    submitted = st.form_submit_button("預測生存結果", type="primary")

if submitted:
    # 欄位名稱與類別代碼沿用資料清理階段的定義。
    passenger = pd.DataFrame([{
        "pclass": pclass, "sex": SEX_CODES[sex], "age": age,
        "sibsp": sibsp, "parch": parch, "fare": fare,
        "embarked": PORT_CODES[embarked],
    }], columns=FEATURES)
    survived = model.predict(passenger)[0]
    survival_index = list(model.classes_).index(1)
    probability = model.predict_proba(passenger)[0, survival_index]
    st.metric("模型估計生存機率", f"{probability:.1%}")
    st.write(f"預測結果：{'生存' if survived else '未生存'}")

with st.expander("資料與模型說明"):
    st.write(f"資料來自 seaborn 的 `titanic` 資料集。以 80% 資料訓練，20% 資料測試，測試集準確率為 {accuracy:.1%}。")
    st.write("缺少的年齡以訓練集的年齡中位數補齊，缺少的登船港口則以訓練集中最常見的港口補齊。")
