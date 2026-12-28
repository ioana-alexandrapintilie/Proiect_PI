import os
import pandas as pd
import tensorflow as tf
from preprocessing import preprocess

RADACINA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAZA = os.path.join(RADACINA, "Data/Multicentre/FetalBiometry-Multicentre-Landmarks-2026")
FOLDER_IMG = BAZA + "/images/MULTICENTRE/Abdomen"
FOLDER_MASTI = os.path.join(RADACINA, "Data/Multicentre/masti_abdomen")
FOLDER_LISTE = os.path.join(RADACINA, "abdomen/list")

def incarca_lista(parte,doar_bune=True):
    #parte este antrenare validare sua test
    df=pd.read_csv(os.path.join(FOLDER_LISTE,"abdomen_"+parte+".csv"))
    if doar_bune:
        df=df[df["masca_buna"]]
    imagini=[os.path.join(FOLDER_IMG,n) for n in df["image_name"]]
    masti=[os.path.join(FOLDER_MASTI,n) for n in df["masca"]]
    return imagini,masti

def citeste_pereche(cale_img, cale_masca):
    #decode_image merge si pt jpg si pt pnt
    img = tf.io.decode_image(tf.io.read_file(cale_img), channels=3, expand_animations=False)
    img=tf.image.convert_image_dtype(img,tf.float32)
    masca=tf.io.decode_png(tf.io.read_file(cale_masca),channels=1)
    #masca salvata cu o si 255 devine 0 si 1
    masca=tf.cast(masca>127,tf.uint8)
    return img, masca

def fa_dataset(imagini, masti):
    return tf.data.Dataset.from_tensor_slices((imagini, masti)) \
        .map(citeste_pereche).map(preprocess)
if __name__ == '__main__':
    import matplotlib.pyplot as plt
    for parte in ["antrenare","validare","test"]:
        imagini,masti=incarca_lista(parte)
        print(parte,len(imagini),"perechi")
    imagini, masti = incarca_lista("antrenare")
    ds=fa_dataset(imagini[:3],masti[:3])
    plt.figure(figsize=(12,6))
    for i, (img, masca) in enumerate(ds):
        print("imagine", img.shape, img.dtype, "masca", masca.shape, masca.dtype, "valori masca", sorted(set(masca.numpy().ravel().tolist())))
        plt.subplot(2,3,i+1); plt.imshow(img); plt.axis('off')
        plt.subplot(2,3,i+4); plt.imshow(masca[..., 0],cmap="gray"); plt.axis('off')
    plt.tight_layout()
    plt.show()