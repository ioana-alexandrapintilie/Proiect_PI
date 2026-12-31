import os
import numpy as np
import pandas as pd

RADACINA=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAZA=os.path.join(RADACINA,"Data/Multicentre/FetalBiometry-Multicentre-Landmarks-2026")
FOLDER_LISTE=os.path.join(RADACINA,"cap_bpd/list")

def lungime_mm(df,nume):
    #distanta dintre cele 2 pcte trecuta in mm
    dx=df[nume+"_2_x"]-df[nume+"_1_x"]
    dy=df[nume+"_2_y"]-df[nume+"_1_y"]
    return np.hypot(dx,dy)*df["px_to_mm_rate"]

if __name__ == "__main__":
    toate = pd.read_csv(os.path.join(BAZA, "annotations/MULTICENTRE/Head.csv"))
    hc18 = pd.read_csv(os.path.join(BAZA, "annotations/HC18/Head.csv"))

    #scot img HC18 pt ca pe ele am antrenat reteaua
    df=toate[~toate["image_name"].isin(hc18["image_name"])].copy()
    print("imagini FP si UCL",len(df))
    #fara calibrare nu am cum sa calculez in mm
    df=df[df["px_to_mm_rate"].notnull()].copy()
    print("cu calibrare",len(df))
    #scot adnotarule gresite cu BPD imposibil de mic
    df["bpd_ref"]=lungime_mm(df,"bpd")
    df["ofd_ref"]=lungime_mm(df,"ofd")
    df=df[df["bpd_ref"]>10].copy()
    print("dupa scoaterea adnotarilor gresite",len(df))
    #img FP au numele cara incepe cu Patient
    df["sursa"]=np.where(df["image_name"].str.startswith("Patient"),"FP","UCL")
    print(df["sursa"].value_counts())

    os.makedirs(FOLDER_LISTE,exist_ok=True)
    df.to_csv(os.path.join(FOLDER_LISTE,"cap_extern.csv"),index=False)