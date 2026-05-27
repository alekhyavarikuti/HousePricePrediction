import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("data.csv")

# Input features
X = data[["Area", "Bedrooms","Age"]]

# Output target
y = data["Price"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict new house price
# User inputs

area = float(input("Enter Area: "))

bedrooms = int(input("Enter Bedrooms: "))

age = int(input("Enter House Age: "))

# Create dataframe

new_house = pd.DataFrame(
    [[area, bedrooms, age]],
    columns=["Area", "Bedrooms", "Age"]
)

# Prediction

prediction = model.predict(new_house)

print("Predicted House Price:", round(prediction[0],2))

y_pred = model.predict(X_test)
score = r2_score(y_test,y_pred)
print("Model Accuaracy:",round(score,2))
# Colorful graph

plt.figure(figsize=(8, 5))

plt.scatter(
    data["Area"],
    data["Price"],
    color="red",
    s=100
)

plt.xlabel("Area (sqft)", fontsize=12)

plt.ylabel("Price", fontsize=12)

plt.title("House Price Prediction Graph", fontsize=15)

plt.grid(True)

plt.show()