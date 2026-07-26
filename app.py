import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

CATEGORICAL_YES_NO = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]
FURNISHING_MAP = {"unfurnished": 0, "semi-furnished": 1, "furnished": 2}

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")


@st.cache_data
def load_data():
    df = pd.read_csv("Housing.csv")
    for col in CATEGORICAL_YES_NO:
        df[col] = df[col].map({"yes": 1, "no": 0})
    df["furnishingstatus"] = df["furnishingstatus"].map(FURNISHING_MAP)
    return df


@st.cache_resource
def train_models(df):
    X = df.drop("price", axis=1)
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    linear_model = LinearRegression().fit(X_train, y_train)
    forest_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(
        X_train, y_train
    )

    models = {"Linear Regression": linear_model, "Random Forest": forest_model}
    metrics = {}
    for name, model in models.items():
        preds = model.predict(X_test)
        metrics[name] = {
            "mse": mean_squared_error(y_test, preds),
            "r2": r2_score(y_test, preds),
        }
    return models, metrics, X.columns.tolist()


housing_data = load_data()
models, metrics, feature_order = train_models(housing_data)

st.title("🏠 House Price Predictor")
st.write(
    "Predict house prices using models trained on the `Housing.csv` dataset "
    "(the same preprocessing and models from the notebook)."
)

model_name = st.sidebar.selectbox("Choose model", list(models.keys()), index=1)
st.sidebar.markdown("### Model performance (held-out test set)")
st.sidebar.metric("R²", f"{metrics[model_name]['r2']:.3f}")
st.sidebar.metric("MSE", f"{metrics[model_name]['mse']:,.0f}")

st.header("Enter house details")

col1, col2 = st.columns(2)
with col1:
    area = st.number_input("Area (sq ft)", min_value=500, max_value=20000, value=5000, step=50)
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
    stories = st.number_input("Stories", min_value=1, max_value=5, value=2)
    parking = st.number_input("Parking spaces", min_value=0, max_value=5, value=1)

with col2:
    mainroad = st.selectbox("On main road?", ["yes", "no"])
    guestroom = st.selectbox("Guest room?", ["yes", "no"])
    basement = st.selectbox("Basement?", ["yes", "no"])
    hotwaterheating = st.selectbox("Hot water heating?", ["yes", "no"])
    airconditioning = st.selectbox("Air conditioning?", ["yes", "no"])
    prefarea = st.selectbox("Preferred area?", ["yes", "no"])
    furnishingstatus = st.selectbox(
        "Furnishing status", ["furnished", "semi-furnished", "unfurnished"]
    )

if st.button("Predict Price", type="primary"):
    input_df = pd.DataFrame(
        [
            {
                "area": area,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "stories": stories,
                "mainroad": 1 if mainroad == "yes" else 0,
                "guestroom": 1 if guestroom == "yes" else 0,
                "basement": 1 if basement == "yes" else 0,
                "hotwaterheating": 1 if hotwaterheating == "yes" else 0,
                "airconditioning": 1 if airconditioning == "yes" else 0,
                "parking": parking,
                "prefarea": 1 if prefarea == "yes" else 0,
                "furnishingstatus": FURNISHING_MAP[furnishingstatus],
            }
        ]
    )[feature_order]

    model = models[model_name]
    prediction = model.predict(input_df)[0]
    st.success(f"### Predicted Price: ₹{prediction:,.0f}")

with st.expander("View raw dataset"):
    st.dataframe(housing_data)
