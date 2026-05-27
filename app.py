import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression

# Page config

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# Custom CSS

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

h1 {
    color: #ff4b4b;
    text-align: center;
}

.stButton>button {
    background-color: #ff4b4b;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
}

.stButton>button:hover {
    background-color: #ff1e1e;
    color: white;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# Dataset

data = pd.read_csv("data.csv")

# Features and target

X = data[["Area", "Bedrooms", "Age"]]

y = data["Price"]

# Train model

model = LinearRegression()

model.fit(X, y)

# Sidebar

st.sidebar.title("🏠 Navigation")

page = st.sidebar.radio(
    "Go to",
    ["Home", "Prediction", "Dataset"]
)

# Home page

if page == "Home":

    st.title("🏠 House Price Prediction")

    st.markdown(
        "## AI Based House Price Prediction System"
    )

    st.image(
        "https://images.unsplash.com/photo-1568605114967-8130f3a36994",
        width=600
    )

    st.info(
        "This machine learning project predicts "
        "house prices based on Area, Bedrooms "
        "and House Age."
    )

# Prediction page

elif page == "Prediction":

    st.title("📈 Predict House Price")

    # Inputs

    area = st.slider(
        "Select Area",
        500,
        5000,
        1500
    )

    bedrooms = st.slider(
        "Select Bedrooms",
        1,
        10,
        3
    )

    age = st.slider(
        "Select House Age",
        0,
        20,
        5
    )

    # Prediction

    if st.button("Predict Price"):

        new_house = pd.DataFrame(
            [[area, bedrooms, age]],
            columns=["Area", "Bedrooms", "Age"]
        )

        prediction = model.predict(new_house)

        # Currency formatting

        formatted_price = (
            f"₹ {prediction[0]:,.2f}"
        )

        # Lakhs/Crores

        lakhs = prediction[0] / 100000

        st.success(
            f"🏡 Predicted Price: {formatted_price}"
        )

        st.write(
            f"### Approx: {lakhs:.2f} Lakhs"
        )

        # Accuracy

        accuracy = model.score(X, y) * 100

        st.metric(
            "Model Accuracy",
            f"{accuracy:.2f}%"
        )

        # Chart

        fig = px.scatter(
            data,
            x="Area",
            y="Price",
            color="Bedrooms",
            size="Bedrooms",
            hover_data=["Age"],
            title="Area vs Price"
        )

        st.plotly_chart(fig)

# Dataset page

elif page == "Dataset":

    st.title("📂 Dataset")

    st.dataframe(data)

    st.write(
        "### Dataset Statistics"
    )

    st.write(data.describe())

# Footer

st.markdown("---")

st.markdown(
    "<center>Made with ❤️ using Streamlit and Machine Learning</center>",
    unsafe_allow_html=True
)