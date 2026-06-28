import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv('supplier_dataset.csv')

## EDA (Exploratory Data Analysis) ##

print("Average Delivery Performance:")
print(df["Delivery_Performance"].mean())
print("Average Quality Score:")
print(df["Quality_Score"].mean())
print("Highest Product Price:")
print(df["Product_Price"].max())
print("Lowest Product Price:")
print(df["Product_Price"].min())
print(df.isnull().sum())

# Outlier detection using IQR method
Q1 = df["Product_Price"].quantile(0.25)
Q3 = df["Product_Price"].quantile(0.75)
IQR = Q3 - Q1
outliers = df[
    (df["Product_Price"] < Q1 - 1.5*IQR) |
    (df["Product_Price"] > Q3 + 1.5*IQR)
]
print(outliers)

# Correlation analysis
corr = df.corr(numeric_only=True)
print(corr)

## Visualization ##
plt.figure(figsize=(8,5))

# Histogram of Delivery_Performance
plt.subplot(2,2,1)
plt.hist(df["Delivery_Performance"], bins=20)
plt.title("Distribution of Delivery Performance")
plt.xlabel("Delivery Performance")
plt.ylabel("Frequency")

# Bar Chart of Average Quality Score by Supplier
plt.subplot(2,2,2)
avg_quality = df.groupby("Supplier_Name")["Quality_Score"].mean()
plt.figure(figsize=(10,5))
avg_quality.plot(kind="bar")
plt.title("Average Quality Score")
plt.ylabel("Quality")

#Product_Price VS Quality
plt.subplot(2,2,3)
plt.figure(figsize=(8,5))
plt.scatter(
    df["Product_Price"],
    df["Quality_Score"]
)
plt.xlabel("Product_Price")
plt.ylabel("Quality Score")
plt.title("Product_Price vs Quality")

#Heat map of Correlation Matrix
plt.subplot(2,2,4)
plt.figure(figsize=(10,8))
sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Matrix")

plt.tight_layout()
plt.show()

## Feature Engineering ##

# Deliver Risk
df["Delivery_Risk"] = 100 - df["Delivery_Performance"]

# Quality Risk
df["Quality_Risk"] = 100 - df["Quality_Score"]

# Historical Risk
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler(feature_range=(0,100))
df["Historical_Risk"] = scaler.fit_transform(
    df[["Historical_Incidents"]]
)

# Overall Risk Score
df["Risk_Score"] = (
    0.40 * df["Delivery_Risk"] +
    0.35 * df["Quality_Risk"] +
    0.25 * df["Historical_Risk"]
)

print(df[[
    "Supplier_Name",
    "Delivery_Risk",
    "Quality_Risk",
    "Historical_Risk",
    "Risk_Score"
]])

## RISK CLASSIFICATION ##
def classify_risk(score):
    if score <= 30:
        return "Green"
    elif score <= 70:
        return "Amber"
    else:
        return "Red"
    
df["Risk_Category"] = df["Risk_Score"].apply(classify_risk)

print(df[[
    "Supplier_Name",
    "Delivery_Risk",
    "Quality_Risk",
    "Historical_Risk",
    "Risk_Score",
    "Risk_Category"
]])


## ML MODEL ##
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib


X = df[[
    "Delivery_Risk",
    "Quality_Risk",
    "Historical_Risk"
]]
y = df["Risk_Category"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model Creation
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Save and Load
joblib.dump(model, "supplier_model.pkl")
loaded_model = joblib.load("supplier_model.pkl")

######################## UP file name: supplier_model.pkl is already saved ########################