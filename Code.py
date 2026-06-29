import pandas as pd


# In[2]:


df = pd.read_csv("novagen_dataset.csv")
df.head()


# In[3]:


X = df.drop("Target", axis = 1)
y = df["Target"]


# In[4]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size = 0.2, random_state = 42
)


# In[5]:
    

num_features = X.select_dtypes(include = ["int64", "float64"]).columns
num_features


# In[6]:


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
preprocessor = ColumnTransformer(
    transformers = [
        ("num", StandardScaler(), num_features)
    ]
)


# In[7]:


from sklearn.linear_model import LogisticRegression
lr = LogisticRegression(
    penalty = "l2",
    solver = "liblinear",
    max_iter = 1000
)


# In[8]:


from sklearn.pipeline import Pipeline

pipe = Pipeline(
    steps = [
        ("preprocessor", preprocessor),
        ("lr_model", lr)
    ]
)


# In[9]:


pipe.fit(X_train, y_train)


# In[10]:


y_pred = pipe.predict(X_test)


# In[11]:


from sklearn.metrics import accuracy_score, recall_score, classification_report
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred))
print("Logistic Regression Recall:", recall_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


# # KNN

# In[12]:


from sklearn.neighbors import KNeighborsClassifier

knn_model = KNeighborsClassifier(
    n_neighbors = 3
)


# In[13]:


knn_pipe = Pipeline(
    steps = [
        ("preprocessing", preprocessor),
        ("knn_training", knn_model)
    ]
)


# In[14]:


knn_pipe.fit(X_train, y_train)


# In[15]:


y_pred_knn = knn_pipe.predict(X_test)
print("KNN Accuracy:", accuracy_score(y_test, y_pred_knn))
print("KNN Recall:", recall_score(y_test, y_pred_knn))
print(classification_report(y_test, y_pred_knn))


# # Random Forest

# In[16]:


from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=200,
)
rf_pipe = Pipeline(
    steps = [
        ("preprocessing", preprocessor),
        ("rf", rf_model)
    ]
)

rf_pipe.fit(X_train, y_train)


# In[18]:


y_pred = rf_pipe.predict(X_test)

print("Accuracy - ", accuracy_score(y_test, y_pred))
print("Recall - ", recall_score(y_test, y_pred))
print("CR - ", classification_report(y_test, y_pred))


# # Gradient Boosting

# In[21]:


from sklearn.ensemble import GradientBoostingClassifier

gb = GradientBoostingClassifier(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

gb.fit(X_train, y_train)


# In[22]:


y_pred_gb = gb.predict(X_test)

print("Gradient Boosting Accuracy:", accuracy_score(y_test, y_pred_gb))
print("Gradient Boosting Recall:", recall_score(y_test, y_pred_gb))
print(classification_report(y_test, y_pred_gb))


# # Voting classifier

# In[23]:


from sklearn.ensemble import VotingClassifier

vc = VotingClassifier(
    estimators = [
        ("lr", lr),
        ("knn", knn_model),
        ("rf", rf_model)
    ],
    voting = "soft"
)

vc_pipe = Pipeline(
    steps = [
        ("preprocessing", preprocessor),
        ("vc", vc)
    ]
)

vc_pipe.fit(X_train, y_train)


# In[25]:


y_pred_vc = vc_pipe.predict(X_test)

print("Accuracy - ", accuracy_score(y_test, y_pred_vc))
print("recall - ", recall_score(y_test, y_pred_vc))
print("cr - ", classification_report(y_test, y_pred_vc))

