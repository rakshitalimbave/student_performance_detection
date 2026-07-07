import pandas as pd
import numpy as np
from sklearn.preprocessing import  LabelEncoder,StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,classification_report
import seaborn as sns
import matplotlib.pyplot as plt

df=pd.read_csv('student_performance_dataset.csv')

le=LabelEncoder()
df['encoder_Internet_Access_at_Home']=le.fit_transform(df['Internet_Access_at_Home'])
df['encoder_pass_fail']=le.fit_transform(df['Pass_Fail'])


features=['Study_Hours_per_Week','Attendance_Rate','Past_Exam_Scores']
scaler=StandardScaler()
df_scaled=df.copy()
df_scaled[features]=scaler.fit_transform(df[features])

x=df_scaled[features]
y=df_scaled['encoder_pass_fail']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

model=LogisticRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)


print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

plt.figure(figsize=(10,6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix Heatmap')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.show()

try:
    Study_Hours_per_Week=float(input("Enter Study Hours per Week: "))
    Attendance_Rate=float(input("Enter Attendance Rate: "))
    Past_Exam_Scores=float(input("Enter Past Exam Scores: "))

    user=pd.DataFrame([[Study_Hours_per_Week, Attendance_Rate, Past_Exam_Scores]], columns=features)
    user_input_scaled=scaler.transform(user)

    prediction=model.predict(user_input_scaled)
    print(f"Predicted Outcome: {'Pass' if prediction[0] == 1 else 'Fail'}")
except ValueError:
    print("Invalid input. Please enter numeric values.")