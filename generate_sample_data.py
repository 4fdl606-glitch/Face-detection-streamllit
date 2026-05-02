#!/usr/bin/env python3
"""
generate_sample_data.py
Run this script to populate sample data for screenshots/demo purposes.
Usage: python generate_sample_data.py
"""
import os, csv, json
from datetime import datetime, date, timedelta

ATTENDANCE_DIR = "attendance_records"
os.makedirs(ATTENDANCE_DIR, exist_ok=True)
os.makedirs("dataset", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Sample students
STUDENTS = [
    {"ID": "S001", "Name": "Arun Kumar"},
    {"ID": "S002", "Name": "Priya Nair"},
    {"ID": "S003", "Name": "Rahul Menon"},
    {"ID": "S004", "Name": "Anjali Das"},
    {"ID": "S005", "Name": "Mohammed Arif"},
]

# Generate attendance for the last 5 days
import random
random.seed(42)

for day_offset in range(5):
    d = date.today() - timedelta(days=day_offset)
    filename = os.path.join(ATTENDANCE_DIR, f"attendance_{d}.csv")

    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["ID","Name","Date","Login Time","Status"])
        writer.writeheader()

        # Randomly pick 3-5 students as present
        present = random.sample(STUDENTS, random.randint(3, 5))
        base_hour = 9
        for i, s in enumerate(present):
            t = f"{base_hour:02d}:{random.randint(0,59):02d}:{random.randint(0,59):02d}"
            writer.writerow({
                "ID": s["ID"],
                "Name": s["Name"],
                "Date": str(d),
                "Login Time": t,
                "Status": "Present"
            })

    print(f"✅ Created {filename} with {len(present)} records")

# Create placeholder dataset folders
for s in STUDENTS:
    folder = os.path.join("dataset", f"{s['ID']}_{s['Name'].replace(' ','_')}")
    os.makedirs(folder, exist_ok=True)
    # Create dummy placeholder file
    with open(os.path.join(folder, ".gitkeep"), "w") as f:
        f.write("")
    print(f"📁 Created dataset folder: {folder}")

print("\n✨ Sample data generation complete!")
print("   Run: streamlit run app.py")
