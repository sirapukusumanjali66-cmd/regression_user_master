import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    "Hours": [1, 2, 3, 4, 5, 6, 7],
    "Marks": [20, 40, 50, 70, 90, 100, 110]
}

df = pd.DataFrame(data)

X = df[["Hours"]]
y = df["Marks"]

model = LinearRegression()
model.fit(X, y)

prediction = model.predict([[7]])

print("Predicted Marks:", prediction[0])
import matplotlib.pyplot as plt
plt.scatter(df["Hours"], df["Marks"], color="blue", label="Actual Marks")
plt.plot(df["Hours"], model.predict(X), color="red", label="Regression Line")
plt.xlabel("Hours Studied")
plt.ylabel("Marks Obtained")
plt.title("Hours Studied vs Marks Obtained")
plt.legend()
plt.show()
