import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# Load data
df = pd.read_csv("data/realistic_career_dataset_22000_rows.csv")

# Drop duplicates or missing rows
df.dropna(inplace=True)

# Encode categorical columns
le_career = LabelEncoder()
df["career_encoded"] = le_career.fit_transform(df["career"])

feature_cols = ["education", "interest", "skill", "personality"]
encoders = {}

for col in feature_cols:
    enc = LabelEncoder()
    df[col] = enc.fit_transform(df[col])
    encoders[col] = enc

# Split data
X = df[feature_cols]
y = df["career_encoded"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Save model + encoders
joblib.dump(model, "career_predictor_real.pkl")
joblib.dump(le_career, "label_encoder_career.pkl")
joblib.dump(encoders, "feature_encoders.pkl")

print("✅ Realistic Career Model trained and saved successfully!")

def predict_career(education, interest, skill, personality):
    # Load saved model and encoders
    model = joblib.load("career_predictor_real.pkl")
    le_career = joblib.load("label_encoder_career.pkl")
    encoders = joblib.load("feature_encoders.pkl")

    input_df = pd.DataFrame([{
        'education': education,
        'interest': interest,
        'skill': skill,
        'personality': personality,
    }])

    # Transform each column using the corresponding encoder
    input_encoded = input_df.copy()
    feature_cols = ["education", "interest", "skill", "personality"]
    for col in feature_cols:
        input_encoded[col] = encoders[col].transform(input_encoded[col])

    pred_encoded = model.predict(input_encoded)[0]
    career = le_career.inverse_transform([pred_encoded])[0]
    return career

print(predict_career("B.Tech", "Investigative", "Programming", "Analytical"))
#print(predict_career("B.Tech", "Investigative", "Programming", "Analytical"))
