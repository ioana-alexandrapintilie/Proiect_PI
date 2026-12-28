import numpy as np
import cv2

def parametri_elipsa(rand):
    t1=np.array([rand["tad_1_x"],rand["tad_1_y"]],dtype=float)
    t2=np.array([rand["tad_2_x"],rand["tad_2_y"]],dtype=float)
    a1=np.array([rand["apad_1_x"],rand["apad_1_y"]],dtype=float)
    a2=np.array([rand["apad_2_x"],rand["apad_2_y"]],dtype=float)
    centru=((t1+t2)/2+(a1+a2)/2)/2
    tad=np.linalg.norm(t2-t1)
    apad=np.linalg.norm(a2-a1)
    unghi=np.degrees(np.arctan2(t2[1]-t1[1],t2[0]-t1[0]))
    return centru, tad, apad, unghi
def masca_abdomen(rand,forma_img):
    centru,tad,apad,unghi=parametri_elipsa(rand)
    masca=np.zeros(forma_img[:2],dtype=np.uint8)
    cv2.ellipse(masca,(int(round(centru[0])),int(round(centru[1]))),(int(round(tad/2)),int(round(apad/2))),unghi,0,360,1,-1)
    return masca
def unghi_intre(r):
    v1=np.array([r["tad_2_x"]-r["tad_1_x"],r["tad_2_y"]-r["tad_1_y"]],dtype=float)
    v2=np.array([r["apad_2_x"]-r["apad_1_x"],r["apad_2_y"]-r["apad_1_y"]],dtype=float)
    cos=abs(np.dot(v1,v2))/(np.linalg.norm(v1)*np.linalg.norm(v2))
    return np.degrees(np.arccos(np.clip(cos,0,1)))
def deplasare_apad(r):
    #dist dintre mij TAD si mij APAD raportata la TAD
    mij_tad=np.array([(r["tad_1_x"]+r["tad_2_x"])/2,(r["tad_1_y"]+r["tad_2_y"])/2])
    mij_apad=np.array([(r["apad_1_x"]+r["apad_2_x"])/2,(r["apad_1_y"]+r["apad_2_y"])/2])
    tad=np.hypot(r["tad_2_x"]-r["tad_1_x"],r["tad_2_y"]-r["tad_1_y"])
    return np.linalg.norm(mij_apad-mij_tad)/tad