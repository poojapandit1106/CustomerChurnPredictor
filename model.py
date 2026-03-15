import pandas as pd
import pickle

from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv('customer_churn_dataset.csv')
#print(df.head())

le = LabelEncoder()
categorical_columns = ["Gender","Subscription Type","Contract Length","Churn"]

for col in categorical_columns:
    df[col] = le.fit_transform(df[col])

X = df[["Age","Gender","Tenure","Usage Frequency","Support Calls","Payment Delay","Subscription Type","Contract Length","Total Spend","Last Interaction"]]
y = df["Churn"]

dtc_model = DecisionTreeClassifier(random_state=65)
dtc_model.fit(X,y)

#pred = dtc_model.predict([[22,0,25,14,4,27,0,0,598,9]])
#print(pred)

model_file = open("dtc_trained_model.pkl", 'wb')
pickle.dump(dtc_model, model_file)
model_file.close()

