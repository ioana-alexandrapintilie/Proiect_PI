import os
import pandas as pd
import cv2
from masti_abdomen import masca_abdomen, unghi_intre, deplasare_apad

RADACINA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAZA = os.path.join(RADACINA, "Data/Multicentre/FetalBiometry-Multicentre-Landmarks-2026")
FOLDER_IMG = BAZA + "/images/MULTICENTRE/Abdomen"
FOLDER_LISTE = os.path.join(RADACINA, "abdomen/list")
FOLDER_MASTI = os.path.join(RADACINA, "Data/Multicentre/masti_abdomen")
os.makedirs(FOLDER_MASTI, exist_ok=True)

def nume_masca(nume_img):
    #aceeasi baza de nume, doar ca vreau sa fie mereu png
    return os.path.splitext(nume_img)[0]+"_masca.png"

for parte in ["antrenare","validare","test"]:
    cale=os.path.join(FOLDER_LISTE,"abdomen_"+parte+".csv")
    df=pd.read_csv(cale)
    #marchez img la care elipsa nu se potriveste
    df["unghi"]=df.apply(unghi_intre,axis=1)
    df["deplasare"]=df.apply(deplasare_apad,axis=1)
    df["masca_buna"]=(df["unghi"]>=75)&(df["deplasare"]<=0.2)
    df["masca"]=df["image_name"].apply(nume_masca)

    for _, rand in df.iterrows():
        img=cv2.imread(os.path.join(FOLDER_IMG,rand["image_name"]))
        masca=masca_abdomen(rand,img.shape)
        #salvez cu 0 si 255 pentru a fi la fel ca la cap
        cv2.imwrite(os.path.join(FOLDER_MASTI,rand["masca"]),masca*255)
    df.to_csv(cale,index=False)
    print(parte,"imagini",len(df),"masti bune",df["masca_buna"].sum(),"excluse",(~df["masca_buna"]).sum())

print("mastile au fost salvate in", FOLDER_MASTI)