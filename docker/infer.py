from self_transcribe import TranscribeModel

jfk_path = "jfk.flac"
model = TranscribeModel("tiny", device="cuda")
segments, info = model.transcribe(jfk_path, word_timestamps=True)
for segment in segments:
    print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))
