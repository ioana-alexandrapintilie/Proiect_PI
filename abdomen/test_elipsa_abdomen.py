import os
import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt



RADACINA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAZA = os.path.join(RADACINA, "Data/Multicentre/FetalBiometry-Multicentre-Landmarks-2026")
FOLDER_IMG = BAZA + "/images/MULTICENTRE/Abdomen"
CSV_ANTR = os.path.join(RADACINA, "abdomen/list/abdomen_antrenare.csv")


def parametri_elipsa(rand):
    #cele 4 puncte
    t1=np.array([rand["tad_1_x"],rand["tad_1_y"]],dtype=float)
    t2=np.array([rand["tad_2_x"],rand["tad_2_y"]],dtype=float)
    a1=np.array([rand["apad_1_x"],rand["apad_1_y"]],dtype=float)
    a2=np.array([rand["apad_2_x"],rand["apad_2_y"]],dtype=float)
    #centrul elipsei este media celor 2 mijloace
    centru=(((t1+t2)/2)+((a1+a2)/2))/2

    #axele sunt lungimile celor 2 diametre
    tad=np.linalg.norm(t2-t1)
    apad=np.linalg.norm(a2-a1)

    #unghiul este directia TAD in grade

    unghi=np.degrees(np.arctan2(t2[1]-t1[1],t2[0]-t1[0]))
    return centru, tad, apad, unghi

def masca_abdomen(rand, forma_imagine):
    centru,tad,apad,unghi = parametri_elipsa(rand)
    masca=np.zeros(forma_imagine[:2],dtype=np.uint8)
    cv2.ellipse(masca,(int(round(centru[0])),int(round(centru[1]))),(int(round(tad/2)),int(round(apad/2))),unghi,0,360,1,-1)
    return masca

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
def unghi_intre(r):
    v1=np.array([r["tad_2_x"]-r["tad_1_x"],r["tad_2_y"]-r["tad_1_y"]],dtype=float)
    v2=np.array([r["apad_2_x"]-r["apad_1_x"],r["apad_2_y"]-r["apad_1_y"]],dtype=float)
    cos=abs(np.dot(v1,v2))/(np.linalg.norm(v1)*np.linalg.norm(v2))
    return np.degrees(np.arccos(np.clip(cos,0,1)))

unghiuri=df.apply(unghi_intre,axis=1)
print("\nunghiul dintre TAD si APAD\n",unghiuri.describe())
print("imagini sub 75 de grade",(unghiuri<75).sum())

