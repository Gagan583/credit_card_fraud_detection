#!/usr/bin/env python
# coding: utf-8

# In[1]:


#roadmap

'''
1.problem understanding

2.data collection

3.data exploration

4.data preprocessing

5.model selection

6.model training

7.model evaluation

8.prediction
'''


# In[8]:


import os
os.getcwd()


# In[10]:


"C:\Users\DELL\Desktop\creditcard.csv"


# In[11]:


import pandas as pd

df = pd.read_csv(r"C:\Users\DELL\Desktop\creditcard.csv")

df.head()


# In[12]:


df.shape()


# In[13]:


df.shape


# In[15]:


df.info()


# In[16]:


df['Class'].value_counts()


# In[17]:


df['Class'].value_counts(normalize=True) * 100


# In[18]:


import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x='Class', data=df)
plt.title("Fraud vs Normal Transactions")
plt.show()


# In[19]:


df.isnull().sum()


# In[20]:


plt.figure(figsize=(8,4))
sns.histplot(df['Amount'], bins=50)
plt.title("Transaction Amount Distribution")
plt.show()


# In[21]:


sns.boxplot(x='Class', y='Amount', data=df)
plt.title("Transaction Amount vs Fraud")
plt.show()


# In[26]:


corr = df.corr()

plt.figure(figsize=(30,18))
sns.heatmap(corr, cmap='coolwarm', annot=True)
plt.title("Feature Correlation Heatmap")
plt.show()


# In[27]:


X = df.drop('Class', axis=1)
y = df['Class']


# In[28]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# In[29]:


print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)


# In[ ]:


from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=20,
    n_jobs=-1,
    random_state=42
)

rf_model.fit(X_train, y_train)


# In[ ]:


y_pred = rf_model.predict(X_test)


# In[ ]:


from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))


# In[32]:


from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=20,
    n_jobs=-1,
    random_state=42
)

rf_model.fit(X_train, y_train)


# In[33]:


y_pred = rf_model.predict(X_test)


# In[34]:


from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))


# In[35]:


import pandas as pd

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(by='Importance', ascending=False)

feature_importance.head(10)


# In[36]:


import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))
sns.barplot(x='Importance', y='Feature', data=feature_importance.head(10))

plt.title("Top 10 Important Features for Fraud Detection")
plt.show()


# In[37]:


sample = X_test.iloc[0].values.reshape(1,-1)

prediction = rf_model.predict(sample)

print("Prediction:", prediction)
print("Actual:", y_test.iloc[0])


# In[ ]:




