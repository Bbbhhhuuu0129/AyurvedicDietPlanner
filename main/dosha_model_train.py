import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# ---- SAMPLE DATASET (replace with real questionnaire data when available) ---- #
data = {
    "sleep_quality": ["Light", "Deep", "Moderate", "Deep", "Light", "Moderate"],
    "digestion": ["Irregular", "Slow", "Strong", "Slow", "Irregular", "Strong"],
    "skin_type": ["Dry", "Oily", "Warm", "Oily", "Dry", "Warm"],
    "mood": ["Anxious", "Calm", "Angry", "Calm", "Anxious", "Angry"],
    "dosha": ["Vata", "Kapha", "Pitta", "Kapha", "Vata", "Pitta"]
}

df = pd.DataFrame(data)

# ---- ENCODE CATEGORICAL FEATURES ---- #
le_sleep = LabelEncoder()
le_digestion = LabelEncoder()
le_skin = LabelEncoder()
le_mood = LabelEncoder()
le_dosha = LabelEncoder()

df["sleep_quality"] = le_sleep.fit_transform(df["sleep_quality"])
df["digestion"] = le_digestion.fit_transform(df["digestion"])
df["skin_type"] = le_skin.fit_transform(df["skin_type"])
df["mood"] = le_mood.fit_transform(df["mood"])
df["dosha"] = le_dosha.fit_transform(df["dosha"])

X = df[["sleep_quality", "digestion", "skin_type", "mood"]]
y = df["dosha"]

# ---- TRAIN MODEL ---- #
model = RandomForestClassifier()
model.fit(X, y)

# ---- SAVE MODEL + ENCODERS ---- #
joblib.dump(model, "dosha_model.pkl")
joblib.dump(le_sleep, "le_sleep.pkl")
joblib.dump(le_digestion, "le_digestion.pkl")
joblib.dump(le_skin, "le_skin.pkl")
joblib.dump(le_mood, "le_mood.pkl")
joblib.dump(le_dosha, "le_dosha.pkl")

print("✅ Dosha model and encoders have been saved successfully!")
