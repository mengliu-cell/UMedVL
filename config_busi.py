from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
FLAIR_WEIGHT_PATH = str(BASE_DIR / 'weights' / 'flair_resnet.pth')
SAM_CHECKPOINT = str(BASE_DIR / 'weights' / 'sam_vit_b_01ec64.pth')
TEXT_MODEL_PATH = str(BASE_DIR / 'weights' / 'medclip-text-pretrained')
OUTPUT_DIR = str(BASE_DIR / 'busi_outputs')
BATCH_SIZE = 4
SEG_CLASS = 2
CLS_CLASS = 3
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-06
EPOCH = 100
TRAIN_NUM = 1270
WHOLE_STEPS = TRAIN_NUM / BATCH_SIZE * EPOCH
CHANGE_EPOCH = 30
POWER = 0.9
BASE_STEPS = TRAIN_NUM / BATCH_SIZE * CHANGE_EPOCH - 1
KL_WEIGHT = 0.1
