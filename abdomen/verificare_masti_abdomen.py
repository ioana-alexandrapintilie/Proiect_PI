import os
import pandas as pd
import cv2
import matplotlib.pyplot as plt

from masti_abdomen import masca_abdomen, unghi_intre, deplasare_apad

RADACINA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAZA = os.path.join(RADACINA, "Data/Multicentre/FetalBiometry-Multicentre-Landmarks-2026")
FOLDER_IMG = BAZA + "/images/MULTICENTRE/Abdomen"
CSV_ANTR = os.path.join(RADACINA, "abdomen/list/abdomen_antrenare.csv")
FOLDER_FIG = os.path.join(RADACINA, "figuri")

df=pd.read_csv(CSV_ANTR)
df["unghi"]=df.apply(unghi_intre,axis=1)
df["deplasare"]=df.apply(deplasare_apad,axis=1)
print("deplasare APDA fata de centr\n",df["deplasare"].describe())
print("imagini cu APAD deplasat peste 20%",(df["deplasare"]>0.2).sum())

#16 img random si cele 4 img cu cel mai mic unghi
normale=df[df["unghi"]>=75].sample(16,random_state=42)
strambe=df.nsmallest(4,"unghi")
alese=pd.concat([normale,strambe])

plt.figure(figsize=(20,14))
for i,(_, rand) in enumerate(alese.iterrows()):
    img=cv2.imread(os.path.join(FOLDER_IMG, rand["image_name"]))
    desen=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    masca=masca_abdomen(rand,img.shape)
    contururi, _ =cv2.findContours(masca,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(desen,contururi,-1,(0,255,0),3)
    for x,y in [("tad_1_x", "tad_1_y"),("tad_2_x","tad_2_y")]:
        cv2.circle(desen,(int(rand[x]),int(rand[y])),8,(255,0,0),-1)
    for x,y in [("apad_1_x","apad_1_y"),("apad_2_x","apad_2_y")]:
        cv2.circle(desen,(int(rand[x]),int(rand[y])),8,(0,0,255),-1)
    plt.subplot(4,5,i+1)
    plt.imshow(desen)
    plt.title(rand["image_name"][:22]+"\nunghi "+str(round(rand["unghi"])),fontsize=8)
    plt.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(FOLDER_FIG, "abdomen_verificare_masti.png"), dpi=100)
plt.show()