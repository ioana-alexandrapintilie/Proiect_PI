import os
import pandas as pd
import numpy as np
import cv2

RADACINA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAZA = os.path.join(RADACINA, "Data/Multicentre/FetalBiometry-Multicentre-Landmarks-2026")
CSV_TRAIN = BAZA + "/annotations/MULTICENTRE/Abdomen_Train.csv"
CSV_TEST = BAZA + "/annotations/MULTICENTRE/Abdomen_Test.csv"
FOLDER_IMG = BAZA + "/images/MULTICENTRE/Abdomen"

def raport(cale_csv, nume):
    df = pd.read_csv(cale_csv)
    print("\n", nume)
    print("numar imagini", len(df))
    print("fara px_to_mm_rate", df["px_to_mm_rate"].isna().sum())
    print("fara SubjectID", df["SubjectID"].isna().sum())
    print("pacienti diferiti", df["SubjectID"].nunique())

    # imagini cu masuratori desenate pe ecran
    cu_meas = df["image_name"].str.contains("_meas", case=False)
    print("imagini cu masuratori pe ecran", cu_meas.sum())

    # imagini din CSV care nu exista in folder
    lipsa = [n for n in df["image_name"] if not os.path.exists(os.path.join(FOLDER_IMG, n))]
    print("imagini care lipsesc din folder", len(lipsa))
    return df

df = raport(CSV_TRAIN, "ANTRENARE")
raport(CSV_TEST, "TEST")

print("\ncoloane", list(df.columns))
print("\nprimele 3 randuri")
print(df.head(3).to_string())

# lungimea TAD si APAD in pixeli
df["tad_px"] = np.hypot(df["tad_2_x"] - df["tad_1_x"], df["tad_2_y"] - df["tad_1_y"])
df["apad_px"] = np.hypot(df["apad_2_x"] - df["apad_1_x"], df["apad_2_y"] - df["apad_1_y"])

# care varianta da milimetri realisti
print("\nTAD in pixeli\n", df["tad_px"].describe())
print("\nTAD ori rata\n", (df["tad_px"] * df["px_to_mm_rate"]).describe())
print("\nTAD impartit la rata\n", (df["tad_px"] / df["px_to_mm_rate"]).describe())

# dimensiunea a 5 imagini
print("\ndimensiuni imagini")
for n in df["image_name"].head(5):
    img = cv2.imread(os.path.join(FOLDER_IMG, n))
    print(n, None if img is None else img.shape)