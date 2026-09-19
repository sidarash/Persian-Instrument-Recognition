import os
import numpy as np
import librosa
import tensorflow as tf
from telegram import Update
from telegram.ext import Application, MessageHandler, CommandHandler, filters, ContextTypes

from config import SAMPLE_RATE, SEGMENT_LENGTH, MFCC_N_MFCC, MFCC_N_FFT, MFCC_HOP_LENGTH, INSTRUMENTS

BOT_TOKEN = "8957157628:AAFC2kdsy0m5ynFE7imDCEUDnbHyekV6RN0" 

model = tf.keras.models.load_model("best_model.keras")


def split_into_segments(y, segment_length=SEGMENT_LENGTH):
    """Split a full audio signal into non-overlapping fixed-length segments."""
    n_segments = len(y) // segment_length
    segments = []
    for i in range(n_segments):
        start = i * segment_length
        segments.append(y[start:start + segment_length])

    # Handle leftover tail (shorter than segment_length) by padding with silence
    remainder = len(y) % segment_length
    if remainder > segment_length * 0.3:  # only keep tail if it's a meaningful chunk
        tail = y[n_segments * segment_length:]
        padded_tail = np.zeros(segment_length)
        padded_tail[:len(tail)] = tail
        segments.append(padded_tail)

    return segments


def compute_mfcc_for_segment(segment):
    """Compute MFCC for one audio segment and reshape for the model."""
    mfcc = librosa.feature.mfcc(
        y=segment,
        sr=SAMPLE_RATE,
        n_mfcc=MFCC_N_MFCC,
        n_fft=MFCC_N_FFT,
        hop_length=MFCC_HOP_LENGTH
    )
    mfcc = mfcc[..., np.newaxis]  # add channel dimension
    return mfcc


async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("در حال پردازش فایل صوتی... لطفاً صبر کنید.")

    # Download the audio file sent by the user
    file = await update.message.effective_attachment.get_file()
    local_path = "temp_audio.ogg"
    await file.download_to_drive(local_path)

    try:
        # Load and resample the whole track
        y, sr = librosa.load(local_path, sr=SAMPLE_RATE)

        # Split into 3-second segments
        segments = split_into_segments(y)

        if len(segments) == 0:
            await update.message.reply_text("فایل صوتی خیلی کوتاه است.")
            return

        # Compute MFCC for every segment and stack into a batch
        mfcc_batch = np.stack([compute_mfcc_for_segment(seg) for seg in segments])

        # Run prediction on all segments at once
        predictions = model.predict(mfcc_batch, verbose=0)  # shape: (n_segments, 6)

        # Average probabilities across all segments
        avg_probabilities = predictions.mean(axis=0)

        # Build the response message
        response_lines = [f"تحلیل بر اساس {len(segments)} قطعه‌ی ۳ ثانیه‌ای:\n"]
        for i, instrument in enumerate(INSTRUMENTS):
            prob = avg_probabilities[i]
            status = "✅" if prob >= 0.5 else "❌"
            response_lines.append(f"{status} {instrument}: {prob*100:.1f}%")

        await update.message.reply_text("\n".join(response_lines))

    except Exception as e:
        await update.message.reply_text(f"خطا در پردازش فایل: {e}")

    finally:
        if os.path.exists(local_path):
            os.remove(local_path)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "سلام! یک فایل صوتی یا آهنگ بفرستید تا سازهای ایرانی موجود در آن "
        "(تار، سنتور، نی، سه‌تار، کمانچه، عود) را تشخیص دهم.\n\n"
        "توجه: این مدل فقط برای موسیقی سنتی ایرانی آموزش دیده و نتایج "
        "برای سبک‌های دیگر ممکن است دقیق نباشد."
    )


def main():
    app = Application.builder().token(BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.AUDIO | filters.VOICE, handle_audio))

    print("Bot is running...")
    app.run_polling()


if __name__ == "__main__":
    main()