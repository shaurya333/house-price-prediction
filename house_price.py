import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Step 1: Create dataset
data = {
    "Area": [1000, 1500, 2000, 2500, 3000],
    "Bedrooms": [2, 3, 3, 4, 4],
    "Price": [300000, 400000, 500000, 600000, 700000]
}

df = pd.DataFrame(data)

print("Dataset:\n", df)

# Step 2: Features and target
X = df[["Area", "Bedrooms"]]
y = df["Price"]

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Predict
y_pred = model.predict(X_test)

# Step 6: Evaluate
error = mean_absolute_error(y_test, y_pred)
print("\nMean Absolute Error:", error)

# Step 7: Predict new input
area = 2200
bedrooms = 3

predicted_price = model.predict([[area, bedrooms]])
print("Predicted price:", predicted_price[0])

# Step 8: Plot
plt.scatter(df["Area"], df["Price"])
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("House Price vs Area")
plt.show()