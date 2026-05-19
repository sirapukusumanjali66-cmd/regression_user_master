import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

data = {
    "Hours": [1,2,3,4,5,6,7,8],
    "Pass":  [0,0,0,0,1,1,1,1]
}

df = pd.DataFrame(data)
X = df[["Hours"]]
y = df["Pass"]
model = LogisticRegression()
model.fit(X, y)
plt.scatter(df["Hours"], df["Pass"])

plt.xlabel("Study Hours")
plt.ylabel("Pass/Fail")
plt.title("Logistic Regression")
plt.show()