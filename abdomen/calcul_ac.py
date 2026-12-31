import cv2
import numpy as np
from biometrie import extrage_contururi, selecteaza_contur, potriveste_elipsa, perimetru_elipsa

def elipsa_in_original(masca,dim_originala):
    h_orig,w_orig=dim_originala
    #maresc masca la dimensiunea ecografiei ca sa nu pierd din margine
    masca_mare=cv2.resize(masca.astype(np.uint8),(w_orig,h_orig),interpolation=cv2.INTER_NEAREST)
    contur=selecteaza_contur(extrage_contururi(masca_mare),h_orig*w_orig)
    #conturul e deja in coordonatele imaginii originale
    return potriveste_elipsa(contur)

def calculeaza_ac(masca,pixel_size,dim_originala):
    elipsa=elipsa_in_original(masca,dim_originala)
    if elipsa is None:
        return {"ac_mm":None,"elipsa_px":None,"motiv":"nu exista un abdomen plauzibil in masca"}
    #diam sunt in px, deci le trec in mm
    _, (d1,d2), _=elipsa
    ac=perimetru_elipsa(d1*pixel_size,d2*pixel_size)
    return {"ac_mm":ac,"elipsa_px":elipsa,"motiv": None}

if __name__=="__main__":
    import os
    import pandas as pd
    from date_abdomen import FOLDER_LISTE,FOLDER_MASTI

    df=pd.read_csv(os.path.join(FOLDER_LISTE,"abdomen_validare.csv"))
    rand=df.iloc[0]
    masca=cv2.imread(os.path.join(FOLDER_MASTI,rand["masca"]),cv2.IMREAD_GRAYSCALE)
    dim=masca.shape
    #fac masca 0 si 1 si o micsorez ca la iesirea retelei
    masca=(masca>127).astype(np.uint8)
    masca=cv2.resize(masca,(128,96),interpolation=cv2.INTER_NEAREST_EXACT)
    print(calculeaza_ac(masca,rand["px_to_mm_rate"],dim))
    print("referinta",perimetru_elipsa(rand["tad_mm"],rand["apad_mm"]))
