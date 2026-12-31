import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config_abdomen import FOLDER_REZ
from date_abdomen import FOLDER_LISTE,FOLDER_IMG,FOLDER_MASTI,fa_dataset
from calcul_ac import calculeaza_ac
from biometrie import perimetru_elipsa

#de unde vine masca: referinta sau zero sau transfer, dupa antrenare pun transfer
#NU AM KERAS momentan
SURSA="referinta"
#pe ce imagini evaluez: validare acum si test doar la final
PARTE="validare"

folder=os.path.join(FOLDER_REZ,SURSA)
os.makedirs(folder,exist_ok=True)

#1 pastrez doar imaginile cu masca buna si cu calibrare
df=pd.read_csv(os.path.join(FOLDER_LISTE,"abdomen_"+PARTE+".csv"))
df=df[df["masca_buna"]]
total=len(df)
df=df[df["px_to_mm_rate"].notna()]
print("imagini cu masca buna",total,"din care cu calibrare",len(df))

imagini=[os.path.join(FOLDER_IMG,n) for n in df["image_name"]]
masti=[os.path.join(FOLDER_MASTI,n) for n in df["masca"]]

#2 incarc reteaua doar daca am nevoie de ea
model=None
if SURSA!="referinta":
    import tensorflow as tf
    from metrice import DiceMetric
    cale_model=os.path.join(folder,"unet_abdomen.keras")
    model=tf.keras.models.load_model(cale_model,custom_objects={"DiceMetric":DiceMetric})

#3 calculez AC pentru fiecare imagine
randuri=[]
for (_,rand),cale_masca,(img,masca_ref) in zip(df.iterrows(),masti,fa_dataset(imagini,masti)):
    #dimensiunea ecografiei originale
    dim=cv2.imread(cale_masca,cv2.IMREAD_GRAYSCALE).shape
    if model is None:
        masca=masca_ref.numpy()[...,0]
    else:
        #reteaua vrea un lot deci adaug o dimensiune in fata
        pred=model.predict(img.numpy()[np.newaxis,...],verbose=0)
        masca=np.argmax(pred[0],axis=-1)
    rezultat=calculeaza_ac(masca,rand["px_to_mm_rate"],dim)
    ac_ref=perimetru_elipsa(rand["tad_mm"],rand["apad_mm"])
    randuri.append({"imagine":rand["image_name"],"ac_ref":ac_ref,"ac_calc":rezultat["ac_mm"],"motiv":rezultat["motiv"]})

#4 erorile
rez=pd.DataFrame(randuri)
rez["ac_calc"]=rez["ac_calc"].astype(float)
rez["eroare_mm"]=rez["ac_calc"]-rez["ac_ref"]
rez["eroare_abs_mm"]=rez["eroare_mm"].abs()
rez["eroare_pct"]=rez["eroare_mm"]/rez["ac_ref"]*100
rez.round(2).to_csv(os.path.join(folder,"rezultate_ac_"+PARTE+".csv"),index=False)

valide=rez.dropna(subset=["ac_calc"])
rezumat=(
    f"sursa={SURSA}\n"
    f"parte={PARTE}\n"
    f"imagini_evaluate={len(rez)}\n"
    f"imagini_fara_rezultat={len(rez)-len(valide)}\n"
    f"mae_mm={valide['eroare_abs_mm'].mean():.2f}\n"
    f"eroare_medie_cu_semn_mm={valide['eroare_mm'].mean():+.2f}\n"
    f"eroare_procentuala_medie={valide['eroare_pct'].abs().mean():.2f}\n"
    f"eroare_maxima_mm={valide['eroare_abs_mm'].max():.2f}\n"
)
with open(os.path.join(folder,"metrici_ac_"+PARTE+".txt"),"w") as f:
    f.write(rezumat)
print(rezumat)
print("Cele mai mari 5 erori:")
print(valide.sort_values("eroare_abs_mm",ascending=False).head(5).round(2).to_string(index=False))

#5 graficul calculat fata de referinta
limite=[rez["ac_ref"].min()-10,rez["ac_ref"].max()+10]
plt.figure(figsize=(6,6))
plt.scatter(valide["ac_ref"],valide["ac_calc"],s=12,alpha=0.6)
plt.plot(limite,limite,"r--",label="potrivire perfecta")
plt.xlabel("AC referinta (mm)")
plt.ylabel("AC calculat (mm)")
plt.title(f"AC calculat vs. referinta ({SURSA}, {PARTE}, {len(valide)} imagini)\nMAE = {valide['eroare_abs_mm'].mean():.2f} mm")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(folder,"ac_vs_referinta_"+PARTE+".png"),dpi=150)
plt.show()
