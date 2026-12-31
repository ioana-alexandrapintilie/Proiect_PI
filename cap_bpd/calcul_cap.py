from abdomen.calcul_ac import elipsa_in_original

def calculeaza_bpd_ofd(masca,pixel_size,dim_originala):
    elipsa=elipsa_in_original(masca,dim_originala)
    if elipsa is None:
        return {"bpd_mm":None,"ofd_mm":None,"elipsa_px":None,"motiv":"nu exista un cap plauzibil in masca"}
    _, (d1,d2), _ =elipsa
    #BPD reprezinta diametru mic, iar OFD diametrul mare
    bpd=min(d1,d2)*pixel_size
    ofd=max(d1,d2)*pixel_size
    return {"bpd_mm":bpd,"ofd_mm":ofd,"elipsa_px":elipsa,"motiv":None}

if __name__=="__main__":
    import os
    import cv2
    import numpy as np
    import pandas as pd
    from data_loader import fill_annotation

    RADACINA=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    BAZA=os.path.join(RADACINA, "Data/Multicentre/FetalBiometry-Multicentre-Landmarks-2026")
    df=pd.read_csv(os.path.join(BAZA, "annotations/HC18/Head.csv"))
    rand= df[df["image_name"] == "000_HC.png"].iloc[0]
    #masca plina a capului micsorata ca la iesirea retelei
    cale_masca=os.path.join(RADACINA,"Data/HC18/training_set/000_HC_Annotation.png")
    masca=fill_annotation(cale_masca.encode())[...,0]
    dim=masca.shape
    masca=cv2.resize(masca,(128,96),interpolation=cv2.INTER_NEAREST_EXACT)
    print(calculeaza_bpd_ofd(masca,rand["px_to_mm_rate"],dim))
    #referinta este distante dintre cele 2 pcte adnotate
    bpd_ref=np.hypot(rand["bpd_2_x"]-rand["bpd_1_x"],rand["bpd_2_y"]-rand["bpd_1_y"])*rand["px_to_mm_rate"]
    ofd_ref=np.hypot(rand["ofd_2_x"]-rand["ofd_1_x"],rand["ofd_2_y"]-rand["ofd_1_y"])*rand["px_to_mm_rate"]
    print("referinta BPD", bpd_ref," OFD", ofd_ref)