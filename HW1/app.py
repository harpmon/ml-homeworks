import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

FOLDER = Path(__file__).parent
DATA_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"


@st.cache_resource
def load_model():
    with open(FOLDER / "model.pickle", "rb") as f:
        return pickle.load(f)


def clean(df):
    """Та же предобработка, что в ноутбуке"""
    df = df.copy()
    for col in ["mileage", "engine", "max_power"]:
        df[col] = df[col].astype(str).str.extract(r"([\d.]+)")[0].astype(float)
    for col, value in saved["medians"].items():
        df[col] = df[col].fillna(value)
    df[["engine", "seats"]] = df[["engine", "seats"]].astype(int)
    return df


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_URL)
    df = df.drop_duplicates(subset=df.columns.drop("selling_price").tolist())
    return clean(df).reset_index(drop=True)


saved = load_model()
pipeline = saved["pipeline"]
num_features = saved["num_features"]
cat_features = saved["cat_features"]
features = num_features + cat_features
data = load_data()

st.title("Сколько стоит машина")
st.caption("Ridge-регрессия на объявлениях о продаже подержанных автомобилей.")

tab_eda, tab_predict, tab_weights = st.tabs(["Данные", "Прогноз", "Веса модели"])

with tab_eda:
    left, right = st.columns(2)
    left.metric("Машин в данных", len(data))
    right.metric("Медианная цена", f"{data['selling_price'].median():,.0f}")

    st.subheader("Распределение признака")
    column = st.selectbox("Признак", ["selling_price"] + num_features)
    log_scale = st.checkbox("Логарифмическая шкала", value=column == "selling_price")
    fig, ax = plt.subplots(figsize=(8, 4))
    values = data.loc[data[column] > 0, column] if log_scale else data[column]
    sns.histplot(values, bins=50, log_scale=log_scale, ax=ax)
    ax.set_ylabel("Количество машин")
    st.pyplot(fig)

    st.subheader("Цена и категории")
    category = st.selectbox("Категория", cat_features)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=data, x=category, y="selling_price", ax=ax)
    ax.set_yscale("log")
    ax.set_ylabel("Цена (лог. шкала)")
    ax.tick_params(axis="x", rotation=20)
    st.pyplot(fig)

    st.subheader("Корреляции")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(data.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig)

with tab_predict:
    st.subheader("Одна машина")
    with st.form("car"):
        left, right = st.columns(2)
        with left:
            year = st.number_input("Год выпуска", 1983, 2020, 2015)
            km_driven = st.number_input("Пробег, км", 0, 2_500_000, 60_000, step=1000)
            mileage = st.number_input("Расход, км на литр", 1.0, 45.0, 19.4)
            engine = st.number_input("Объём двигателя, см³", 600, 4000, 1248)
            max_power = st.number_input("Мощность, л.с.", 30.0, 400.0, 82.0)
        with right:
            choice = {col: st.selectbox(col, sorted(data[col].unique()),
                                        index=sorted(data[col].unique()).index(data[col].mode()[0]))
                      for col in cat_features}
        submitted = st.form_submit_button("Предсказать")

    if submitted:
        car = pd.DataFrame([{"year": year, "km_driven": km_driven, "mileage": mileage,
                             "engine": engine, "max_power": max_power, **choice}])
        price = pipeline.predict(car[features])[0]
        if price > 0:
            st.metric("Цена", f"{price:,.0f}")
        else:
            st.warning("Модель выдала отрицательную цену. Для старых и слабых машин она работает плохо.")

    st.subheader("Прогноз по файлу")
    uploaded = st.file_uploader("CSV с машинами", type="csv")
    if uploaded is None:
        st.info("Нужны те же столбцы, что в исходных данных. Пример: cars_example.csv в репозитории.")
    else:
        batch = pd.read_csv(uploaded)
        missing = [col for col in features if col not in batch.columns]
        if missing:
            st.error(f"В файле нет столбцов: {', '.join(missing)}")
        else:
            batch["predicted_price"] = pipeline.predict(clean(batch)[features]).round()
            negative = int((batch["predicted_price"] < 0).sum())
            if negative:
                st.warning(f"Отрицательных прогнозов: {negative}. Им верить нельзя.")
            st.dataframe(batch, hide_index=True)
            st.download_button("Скачать прогнозы", batch.to_csv(index=False).encode("utf-8"),
                               file_name="predictions.csv", mime="text/csv", on_click="ignore")

with tab_weights:
    names = [name.split("__", 1)[1] for name in pipeline["prep"].get_feature_names_out()]
    weights = pd.Series(pipeline["model"].coef_, index=names).sort_values(key=abs)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(weights.index, weights, color=["tab:red" if w < 0 else "tab:blue" for w in weights])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Вес")
    ax.set_title("Веса Ridge-регрессии")
    st.pyplot(fig)
    st.markdown(
        "Синие признаки повышают цену, красные снижают. Числовые признаки стандартизованы: вес показывает, "
        "насколько меняется цена при росте признака на одно стандартное отклонение. Вес категории — это разница "
        "с базовой категорией, которую убрали при кодировании. У редких категорий (например, 4 машины "
        "Test Drive Car) веса ненадёжные."
    )
