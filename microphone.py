"""Record a short question in memory. No audio file is written to disk."""
import io
import wave


def record(seconds=8):
    import sounddevice as sd

    rate = 16000
    samples = sd.rec(seconds * rate, samplerate=rate, channels=1, dtype="int16")
    sd.wait()

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())
    return buffer.getvalue()
