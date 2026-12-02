#TITLE-Placement Eligibility Prediction

# Step 1 – Import libraries

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


data = {
    'Aptitude_Score':[30, 35, 40, 45, 50, 55, 60, 65, 70, 75,
                   80, 85, 90, 42, 48, 58, 68, 78, 88, 95],
    'Communication_Score':[35, 40, 45, 42, 50, 55, 60, 65, 70, 72,
                        75, 80, 85, 38, 48, 52, 68, 76, 82, 9],
    'Selected':[0, 0, 0, 0, 0, 0, 1, 1, 1, 1,
              1, 1, 1, 0, 0, 0, 1, 1, 1, 1]
}

df = pd.DataFrame(data)
print("DataSet:")
print(df)


# 2. Separate X and y
X = df[['Aptitude_Score', 'Communication_Score']]
y = df['Selected']

# 3. Create Pipeline
model = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression())
])

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train model
model.fit(X_train, y_train)

# 6. Test model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# 7. Save model
joblib.dump(model, 'Placement_Eligibility_Prediction.pkl')

print("Model saved successfully!")

#8 .How to download the PKL file from Colab:

from google.colab import files

files.download('Placement_Eligibility_Prediction.pkl')
