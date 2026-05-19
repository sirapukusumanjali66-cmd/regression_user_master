import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

data = {
    'StudyHours': [2, 3, 4, 5, 6, 7, 8, 1],
    'Attendance': [30, 35, 40, 60, 65, 70, 85, 20],
    'Result': [0, 0, 0, 1, 1, 1, 1, 0]
}
df = pd.DataFrame(data)
print(df)
X = df[['StudyHours', 'Attendance']]
y = df['Result']
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
model = SVC(kernel='linear')
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Predicted Values:", y_pred)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
new_data = [[6, 75]]
prediction = model.predict(new_data)
if prediction[0] == 1:
    print("Pass")
else:
    print("Fail")
colors = ['red' if value == 0 else 'blue' for value in y]
plt.scatter(df['StudyHours'], df['Attendance'], c=colors)
plt.xlabel("Study Hours")
plt.ylabel("Attendance")
plt.title("Student Pass/Fail Dataset")
plt.show()