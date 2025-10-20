from flask import Flask, render_template, request, send_file
import pandas as pd
import os
import joblib
import sqlite3
import json
from datetime import datetime
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

app = Flask(__name__)

# ---------------- PATH SETUP ---------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "diet_plans.db")

# ---------------- DATA & MODEL LOADING ---------------- #
df = pd.read_csv(r"C:\Users\bhuvan\Downloads\ayurvedic_food_dataset (1).csv")


# ML Model + Encoders
dosha_model = joblib.load(os.path.join(BASE_DIR, "dosha_model.pkl"))
le_sleep = joblib.load(os.path.join(BASE_DIR, "le_sleep.pkl"))
le_digestion = joblib.load(os.path.join(BASE_DIR, "le_digestion.pkl"))
le_skin = joblib.load(os.path.join(BASE_DIR, "le_skin.pkl"))
le_mood = joblib.load(os.path.join(BASE_DIR, "le_mood.pkl"))
le_dosha = joblib.load(os.path.join(BASE_DIR, "le_dosha.pkl"))

# ---------------- DATABASE SETUP ---------------- #
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS diet_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            age INTEGER,
            gender TEXT,
            prakriti TEXT,
            agni TEXT,
            predicted_dosha TEXT,
            breakfast TEXT,
            lunch TEXT,
            dinner TEXT,
            avoided_foods TEXT,
            created_at TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# ---------------- RECOMMENDATION ENGINE ---------------- #
def recommend_foods(dosha):
    if dosha == "Vata":
        foods = df[df["Property"].str.contains("Warm|Oily|Heavy", case=False, na=False)]
        avoid = df[df["Property"].str.contains("Cold|Dry|Raw", case=False, na=False)]
    elif dosha == "Pitta":
        foods = df[df["Property"].str.contains("Cooling|Light", case=False, na=False)]
        avoid = df[df["Property"].str.contains("Hot|Heating|Spicy", case=False, na=False)]
    elif dosha == "Kapha":
        foods = df[df["Property"].str.contains("Light|Dry|Heating", case=False, na=False)]
        avoid = df[df["Property"].str.contains("Heavy|Sweet|Oily", case=False, na=False)]
    else:
        foods = df
        avoid = pd.DataFrame()

    breakfast = foods.sample(n=min(2, len(foods))).to_dict(orient="records")
    lunch = foods.sample(n=min(3, len(foods))).to_dict(orient="records")
    dinner = foods.sample(n=min(2, len(foods))).to_dict(orient="records")
    return breakfast, lunch, dinner, avoid.head(5).to_dict(orient="records")

# ---------------- ROUTES ---------------- #
@app.route("/", methods=["GET", "POST"])
def index():
    diet_plan = None
    avoided_foods = None

    if request.method == "POST":
        # Get questionnaire responses
        sleep = request.form["sleep_quality"]
        digestion = request.form["digestion"]
        skin = request.form["skin_type"]
        mood = request.form["mood"]

        # Predict dosha
        X_new = pd.DataFrame({
            "sleep_quality": le_sleep.transform([sleep]),
            "digestion": le_digestion.transform([digestion]),
            "skin_type": le_skin.transform([skin]),
            "mood": le_mood.transform([mood])
        })

        predicted_dosha = le_dosha.inverse_transform([dosha_model.predict(X_new)[0]])[0]

        # User Profile
        profile = {
            "name": request.form["name"],
            "age": request.form["age"],
            "gender": request.form["gender"],
            "prakriti": request.form["prakriti"],
            "dosha": predicted_dosha,
            "agni": request.form["agni"]
        }

        # Generate recommendations
        breakfast, lunch, dinner, avoided_foods = recommend_foods(profile["dosha"])
        diet_plan = {**profile, "breakfast": breakfast, "lunch": lunch, "dinner": dinner}

        # Save to DB
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO diet_records 
            (name, age, gender, prakriti, agni, predicted_dosha, breakfast, lunch, dinner, avoided_foods, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            profile["name"], profile["age"], profile["gender"], profile["prakriti"],
            profile["agni"], profile["dosha"],
            json.dumps(breakfast), json.dumps(lunch), json.dumps(dinner), json.dumps(avoided_foods),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))
        conn.commit()
        conn.close()

        app.config["diet_plan"] = diet_plan
        app.config["avoided_foods"] = avoided_foods

    return render_template("index.html", diet_plan=diet_plan, avoided_foods=avoided_foods)

@app.route("/records")
def view_records():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT name, age, gender, prakriti, agni, predicted_dosha, created_at FROM diet_records ORDER BY created_at DESC")
    records = cursor.fetchall()
    conn.close()
    return render_template("records.html", records=records)

@app.route("/download-pdf")
def download_pdf():
    diet_plan = app.config.get("diet_plan")
    avoided_foods = app.config.get("avoided_foods")
    file_path = os.path.join(BASE_DIR, "diet_plan.pdf")
    doc = SimpleDocTemplate(file_path)
    styles = getSampleStyleSheet()
    elements = []

    if diet_plan:
        elements.append(Paragraph(f"Diet Plan for {diet_plan['name']} (Age {diet_plan['age']}, {diet_plan['gender']})", styles["Title"]))
        elements.append(Paragraph(f"Prakriti: {diet_plan['prakriti']} | Predicted Dosha: {diet_plan['dosha']} | Agni: {diet_plan['agni']}", styles["Normal"]))
        elements.append(Spacer(1, 12))

        for meal in ["breakfast", "lunch", "dinner"]:
            elements.append(Paragraph(meal.capitalize(), styles["Heading2"]))
            data = [["Food", "Calories", "Taste", "Property"]]
            for food in diet_plan[meal]:
                data.append([food["Food Name"], food["Calories"], food["Rasa (Taste)"], food["Property"]])
            table = Table(data, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("GRID", (0, 0), (-1, -1), 1, colors.black)
            ]))
            elements.append(table)
            elements.append(Spacer(1, 12))

        elements.append(Paragraph("⚠ Foods to Avoid", styles["Heading2"]))
        avoid_data = [["Food", "Property"]]
        for food in avoided_foods:
            avoid_data.append([food["Food Name"], food["Property"]])
        avoid_table = Table(avoid_data, hAlign="LEFT")
        avoid_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.red),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("GRID", (0, 0), (-1, -1), 1, colors.black)
        ]))
        elements.append(avoid_table)

    doc.build(elements)
    return send_file(file_path, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
