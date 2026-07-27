import os
# 1

# مسیرها
RAW_AUDIO_DIR = "raw_audio"
OUTPUT_DIR = "mixed_dataset"

# سازها (ترتیب مهم است - همین ترتیب در بردار برچسب استفاده می‌شود)
INSTRUMENTS = ["Tar", "Santur", "Ney", "Setar", "Kamancheh", "Ud"]

# پارامترهای صوتی
SAMPLE_RATE = 44100
SEGMENT_DURATION = 3.0  
SEGMENT_LENGTH = int(SAMPLE_RATE * SEGMENT_DURATION)

# آستانه‌ی حذف برچسب (دسی‌بل)
SILENCE_THRESHOLD_DB = -60

# پارامترهای میکس
MIN_INSTRUMENTS_PER_MIX = 0
MAX_INSTRUMENTS_PER_MIX = 6
GAIN_RANGE_DB = (-6, 3)  # گین تصادفی بین این بازه به هر ساز اعمال می‌شود

# تقسیم داده (در سطح فایل، نه در سطح قطعه)
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# تعداد میکس‌هایی که برای هر split ساخته می‌شود
N_MIXES_TRAIN = 4000
N_MIXES_VAL = 600
N_MIXES_TEST = 600

RANDOM_SEED = 42

# MFCC parameters (matching Blaszke et al. paper)
MFCC_N_MFCC = 40          # number of MFCC bins
MFCC_N_FFT = 1024         # Hamming window length (samples)
MFCC_HOP_LENGTH = 512     # window step (samples)