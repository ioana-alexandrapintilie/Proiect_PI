import os

# valori fixe pentru antrenarea pe abdomen
SEED = 42
EPOCHS = 60
BATCH_SIZE = 32
BUFFER_SIZE = 600
PATIENCE = 8
LR_TRANSFER = 1e-4

# cai
RADACINA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_CAP = os.path.join(RADACINA, "unet_fetal_head.keras")
FOLDER_REZ = os.path.join(RADACINA, "abdomen/rezultate")