import os
import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt
from masti_abdomen import parametri_elipsa, masca_abdomen, unghi_intre


RADACINA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAZA = os.path.join(RADACINA, "Data/Multicentre/FetalBiometry-Multicentre-Landmarks-2026")
FOLDER_IMG = BAZA + "/images/MULTICENTRE/Abdomen"
CSV_ANTR = os.path.join(RADACINA, "abdomen/list/abdomen_antrenare.csv")

df=pd.read_csv(CSV_ANTR)
rand=df.iloc[0]
img=cv2.imread(os.path.join(FOLDER_IMG,rand["image_name"]))
masca=masca_abdomen(rand,img.shape)

centru, tad, apad, unghi = parametri_elipsa(rand)
print("imagine",rand["image_name"],"dimensiune",img.shape)
print("centru",centru,"TAD px",round(tad,1),"APAD px",round(apad,1),"unghi",round(unghi,1))
print("pixeli in masca",masca.sum())

#desen imagine cu pcte si conturul mastii

desen=cv2.cvtColor(img,cv2.COLOR_BGR2RGB).copy()
contururi, _ =cv2.findContours(masca,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
cv2.drawContours(desen,contururi,-1,(0,255,0),2)
for x,y in [("tad_1_x","tad_1_y"),("tad_2_x","tad_2_y")]:
    cv2.circle(desen, (int(rand[x]), int(rand[y])), 6, (255, 0, 0), -1)
for x,y in [("apad_1_x","apad_1_y"),("apad_2_x","apad_2_y")]:
    cv2.circle(desen, (int(rand[x]), int(rand[y])), 6, (0, 0, 255), -1)

plt.figure(figsize=(12,5))
plt.subplot(1,2,1); plt.imshow(desen); plt.title("puncte TAD rosu APAD albastru si elipsa"); plt.axis("off")
plt.subplot(1,2,2); plt.imshow(masca,cmap="gray"); plt.title("masca"); plt.axis("off")
plt.tight_layout()
plt.show()

#vf pe toate img cat de perpendiculare sunt diametrele

unghiuri=df.apply(unghi_intre,axis=1)
print("\nunghiul dintre TAD si APAD\n",unghiuri.describe())
print("imagini sub 75 de grade",(unghiuri<75).sum())

