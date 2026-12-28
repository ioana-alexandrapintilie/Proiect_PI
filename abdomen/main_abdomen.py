import os
import tensorflow as tf

from config_abdomen import SEED,EPOCHS,BATCH_SIZE,BUFFER_SIZE,PATIENCE,LR_TRANSFER,MODEL_CAP,FOLDER_REZ
from date_abdomen import incarca_lista,fa_dataset
from unet import build_model
from metrice import DiceMetric,evaluate_dataset
from evaluate import save_training_log,plot_training_history

#aleg experimentul zero sau transfer
EXPERIMENT="zero"

tf.keras.utils.set_random_seed(SEED)
folder=os.path.join(FOLDER_REZ,EXPERIMENT)
os.makedirs(folder,exist_ok=True)
cale_model=os.path.join(folder,"unet_abdomen.keras")

#1 datele
img_a,msk_a=incarca_lista("antrenare")
img_v,msk_v=incarca_lista("validare")
img_t,msk_t=incarca_lista("test")
print("antrenare",len(img_a),"validare",len(img_v),"test",len(img_t))

train_ds=fa_dataset(img_a,msk_a).cache().shuffle(BUFFER_SIZE,seed=SEED).batch(BATCH_SIZE)
val_ds=fa_dataset(img_v,msk_v).cache().batch(BATCH_SIZE)
test_ds=fa_dataset(img_t,msk_t).batch(BATCH_SIZE)

#2 modelul
if EXPERIMENT=="zero":
    #retea noua cu greutati aleatoare
    model=build_model()
else:
    #pornesc de la reteaua antrenata pe cap
    model=tf.keras.models.load_model(MODEL_CAP,custom_objects={"DiceMetric":DiceMetric})
    model.compile(optimizer=tf.keras.optimizers.Adam(LR_TRANSFER),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
                  metrics=["accuracy",DiceMetric()])
print("experiment",EXPERIMENT)

#3 antrenare cu oprire automata si salvez cel mai bun model
callbacks=[
    tf.keras.callbacks.EarlyStopping(monitor="val_dice",mode="max",patience=PATIENCE,restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint(cale_model,monitor="val_dice",mode="max",save_best_only=True)
]
istoric=model.fit(train_ds,epochs=EPOCHS,validation_data=val_ds,callbacks=callbacks)
save_training_log(istoric,path=os.path.join(folder,"training_log.txt"))

#4 evaluez cel mai bun model pe validare si test
best=tf.keras.models.load_model(cale_model,custom_objects={"DiceMetric":DiceMetric})
evaluate_dataset(best,val_ds,path=os.path.join(folder,"validation_metrics.txt"))
evaluate_dataset(best,test_ds,path=os.path.join(folder,"test_metrics.txt"))

#5 graficul la final ca sa nu opreasca antrenarea
plot_training_history(istoric,path=os.path.join(folder,"training_history.png"))