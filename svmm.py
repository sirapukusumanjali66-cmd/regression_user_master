import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
data = {
    'StudyHours': [2, 3, 5, 1, 4, 6,7, 8,9,10],
    'Attendance': [30,35,40,60,65,70,20,25,30,35],
    'Passed': [0, 0, 1, 1, 1, 1, 0, 1, 1, 1]
}
df = pd.DataFrame(data)
print(df)
X = df[['StudyHours', 'Attendance']]
y = df['Passed']    
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = SVC(kernel='linear')
model.fit(X_train, y_train)
y_pred = model.predict(X_test)                      
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')
plt.scatter(df['StudyHours'], df['Attendance'], c=df['Passed'], cmap='bwr')
plt.xlabel('Study Hours')
plt.ylabel('Attendance')
plt.title('Study Hours vs Attendance')
plt.colorbar(label='Passed')
plt.show()

