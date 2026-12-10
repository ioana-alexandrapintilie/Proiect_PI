import os
import pandas as pd
import numpy as np
#TAD- diametru transversal, APAD- diametru antero-posterior
RADACINA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAZA = os.path.join(RADACINA, "Data/Multicentre/FetalBiometry-Multicentre-Landmarks-2026")
CSV_TRAIN = BAZA + "/annotations/MULTICENTRE/Abdomen_Train.csv"
CSV_TEST = BAZA + "/annotations/MULTICENTRE/Abdomen_Test.csv"
FOLDER_REZ= os.path.join(RADACINA,"abdomen/list")
os.makedirs(FOLDER_REZ,exist_ok=True)

def pacient(rand):
    nume=rand["image_name"]
    if nume.startswith("Patient"):
        return "FP_"+nume.split("_")[0].replace("Patient","")
    return "UCL_"+nume.split("_")[0]
def pregateste(cale_csv):
    df=pd.read_csv(cale_csv)
    df["pacient"]=df.apply(pacient,axis=1)
    df["tad_mm"]=np.hypot(df["tad_2_x"]-df["tad_1_x"],df["tad_2_y"]-df["tad_1_y"])*df["px_to_mm_rate"]
    df["apad_mm"]=np.hypot(df["apad_2_x"]-df["apad_1_x"],df["apad_2_y"]-df["apad_1_y"])*df["px_to_mm_rate"]
    gresite=(df["tad_mm"]<20)|(df["apad_mm"]<20)
    df.loc[gresite,["px_to_mm_rate","tad_mm","apad_mm"]]=np.nan
    return df
train=pregateste(CSV_TRAIN)
test=pregateste(CSV_TEST)

ciudate=train[(train["tad_mm"]<20)|(train["apad_mm"]<20)]
print("imagine cu TAD sau APAD <20 mm",len(ciudate))
print(ciudate[["image_name","tad_mm","apad_mm","px_to_mm_rate"]].to_string())

#verifiare ca pacientii sa nu se afle si in train si in test

comuni=set(train["pacient"])&set(test["pacient"])
print("\n pacienti comuni intre train si test",len(comuni))
# scot din antrenare pacientii care apar si in test
inainte=len(train)
train=train[~train["pacient"].isin(comuni)]
print("imagini scoase din antrenare", inainte-len(train))

#impartire in antrenare si validare pe pacienti
rng=np.random.default_rng(42)
pacienti = np.array(sorted(train["pacient"].unique()))
pacienti = rng.permutation(pacienti)
nr_val=int(0.15*len(pacienti))
pacienti_val=set(pacienti[:nr_val])

val=train[train["pacient"].isin(pacienti_val)]
antr=train[~train["pacient"].isin(pacienti_val)]

print("\nantrenare, ",len(antr),"imagini",antr["pacient"].nunique(),"pacienti")
print("validare",len(val),"imagini",val["pacient"].nunique(),"pacienti")
print("test",len(test),"imagini",test["pacient"].nunique(),"pacienti")
print("test cu calibrare",test["px_to_mm_rate"].notna().sum())

antr.to_csv(os.path.join(FOLDER_REZ, "abdomen_antrenare.csv"), index=False)
val.to_csv(os.path.join(FOLDER_REZ, "abdomen_validare.csv"), index=False)
test.to_csv(os.path.join(FOLDER_REZ, "abdomen_test.csv"), index=False)
print("\nlistele au fost salvate in", FOLDER_REZ)


#vf 1: cele mai mici diametere
print("\nTAD minim", train["tad_mm"].min(),"APD minim", train["apad_mm"].min())
#vf 2 pacienti comuni
print("\n pacienti comuni", sorted(comuni))
coloane=["image_name","SubjectID","pacient","Split"]
print(train[train["pacient"].isin(comuni)][coloane].to_string())
print(test[test["pacient"].isin(comuni)][coloane].to_string())