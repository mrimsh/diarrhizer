"""Local speaker embeddings for voice profiles."""

from functools import cached_property
from pathlib import Path

from diarrhizer.adapters.ffmpeg import FFmpegAdapter

MODEL_REPO = "pyannote/wespeaker-voxceleb-resnet34-LM"
MODEL_REVISION = "837717ddb9ff5507820346191109dc79c958d614"
EMBEDDING_MODEL = f"{MODEL_REPO}@{MODEL_REVISION}"


# [SEMANTIC-BEGIN] VOICE:CLEAN_SAMPLE
# @purpose: Keep continuous speech for enrollment and timed verification
# @description: Measure 20 ms frames against the excerpt's level. Trim quiet edges and split at
#   pauses of at least 300 ms. Short gaps between syllables stay intact. Never join separate runs.
# @inputs: mono floating-point PCM, sample rate and minimum duration in seconds
# @outputs: sample offsets of the longest usable run, pause flag and a slice for enrollment
# @see: ADAPTER:SPEAKER_EMBEDDING, VOICE:JOB_SAMPLES
def _speech_bounds(samples, rate: int, minimum: float) -> tuple[int, int, bool]:
    import numpy as np

    frame = rate // 50
    count = len(samples) // frame
    if count * frame < minimum * rate:
        return 0, 0, False
    frames = samples[:count * frame].reshape(count, frame)
    power = np.mean(frames ** 2, axis=1)
    # -66 dBFS absolute floor, or 32 dB below the loudest decile for this microphone.
    threshold = max(10 ** (-66 / 10), np.percentile(power, 90) * 10 ** (-32 / 10))
    active = np.flatnonzero(power > threshold)
    if not active.size:
        return 0, 0, False
    runs = np.split(active, np.flatnonzero(np.diff(active) > 15) + 1)
    pause = len(runs) > 1 or active[0] >= 15 or count - active[-1] - 1 >= 15
    for run in sorted(runs, key=lambda r: r[-1] - r[0], reverse=True):
        start, stop = run[0] * frame, (run[-1] + 1) * frame
        if stop - start >= minimum * rate and len(run) * frame >= (stop - start) * 0.6:
            return int(start), int(stop), bool(pause)
    return 0, 0, bool(pause)


def _clean_sample(samples, rate: int, minimum: float):
    start, stop, _ = _speech_bounds(samples, rate, minimum)
    return samples[start:stop]
# [SEMANTIC-END] VOICE:CLEAN_SAMPLE


# [SEMANTIC-BEGIN] VOICE:EXCERPT
# @purpose: Compare crops of one decoded solo window without seeking into other speakers
# @description: Trim inward by exact sample counts. Preserve source times across trims.
#   Every crop must retain a second of audio. The clean view never stitches runs together.
# @inputs: encoder, decoded mono PCM and absolute start
# @outputs: bounded excerpt views or embeddings of the requested crop
# @sideEffects: Calls the shared local model on demand
# @see: ADAPTER:SPEAKER_EMBEDDING, VOICE:CLEAN_SAMPLE, DIARIZE:STABILITY
class VoiceExcerpt:
    def __init__(self, encoder, samples, start: float):
        self.encoder = encoder
        self.samples = samples
        self.start = start
        self.rate = FFmpegAdapter.TARGET_SAMPLE_RATE
        self.duration = len(samples) / self.rate
        self._embeddings = {}

    def _slice(self, left: int, right: int):
        if left < 0 or right > len(self.samples) or right - left < self.rate:
            return None
        return VoiceExcerpt(self.encoder, self.samples[left:right], self.start + left / self.rate)

    def trim(self, left_ms: int, right_ms: int):
        return self._slice(left_ms * self.rate // 1000, len(self.samples) - right_ms * self.rate // 1000)

    @cached_property
    def bounds(self):
        return _speech_bounds(self.samples, self.rate, 1.0)

    def speech(self):
        left, right, _ = self.bounds
        return self._slice(left, right)

    @property
    def has_pause(self) -> bool:
        return self.bounds[2]

    def encode(self, percent: int = 100) -> list[float] | None:
        if percent not in self._embeddings:
            n = len(self.samples)
            part = self.samples[n * (100 - percent) // 200:n * (100 + percent) // 200]
            self._embeddings[percent] = self.encoder._encode_samples(part) if len(part) >= self.rate else None
        return self._embeddings[percent]

    def central_second(self):
        start = (len(self.samples) - self.rate) // 2
        return self.encoder._encode_samples(self.samples[start:start + self.rate]) if start >= 0 else None
# [SEMANTIC-END] VOICE:EXCERPT


# [SEMANTIC-BEGIN] ADAPTER:SPEAKER_EMBEDDING
# @purpose: Encode a single-speaker excerpt locally with a fixed WeSpeaker checkpoint
# @description: Decode only the requested excerpt. Load WeSpeaker on CPU on the first usable
#   input. Reuse an existing model cache offline and request only the pinned public weights on a cache miss.
#   Filter pauses for enrollment and expose the exact retained speech time for sample playback.
#   Reuse decoded samples for boundary and pause verification. Support an explicit audio stream.
# @inputs: local audio path, start, duration, optional minimum clean length and center crop flag
# @outputs: timed excerpt or embedding as floats, None for unusable input
# @sideEffects: Calls FFmpeg and may populate the Hugging Face model cache; audio stays local
# @errors: RuntimeError for model loading or decoding failures
# @see: ADAPTER:FFMPEG, VOICE:JOB_SAMPLES, VOICE:CLEAN_SAMPLE
class SpeakerEmbedding:
    def __init__(self, track: int | None = None) -> None:
        self._ffmpeg = FFmpegAdapter()
        self._inference = None
        self.track = track
        self.last_speech = None

    def _load_model(self):
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
        from pyannote.audio import Inference, Model
        from pyannote.audio.core.model import CACHE_DIR

        options = {"repo_id": MODEL_REPO, "filename": "pytorch_model.bin", "revision": MODEL_REVISION}
        try:
            checkpoint = try_to_load_from_cache(**options, cache_dir=CACHE_DIR)
            if not isinstance(checkpoint, str):
                checkpoint = try_to_load_from_cache(**options)
            if not isinstance(checkpoint, str):
                checkpoint = hf_hub_download(**options, cache_dir=CACHE_DIR, token=False)
            model = Model.from_pretrained(checkpoint)
            return Inference(model, window="whole")
        except Exception as exc:
            raise RuntimeError(f"Не удалось загрузить модель голосовых профилей WeSpeaker: {exc}") from exc

    def excerpt(self, path: Path, start: float, duration: float) -> VoiceExcerpt | None:
        import numpy as np

        pcm = self._ffmpeg.decode_excerpt(path, start, duration, self.track)
        samples = np.frombuffer(pcm, dtype="<f4")
        rate = self._ffmpeg.TARGET_SAMPLE_RATE
        if samples.size < rate * duration * 0.9:
            return None
        return VoiceExcerpt(self, samples, start)

    def encode(self, path: Path, start: float, duration: float, *,
               min_speech: float = 0, center: bool = False) -> list[float] | None:
        self.last_speech = None
        clip = self.excerpt(path, start, duration)
        if clip is None:
            return None
        if center:
            return clip.encode(80)
        samples = clip.samples
        if min_speech:
            left, right, _ = _speech_bounds(samples, clip.rate, min_speech)
            samples = samples[left:right]
            if right > left:
                self.last_speech = (start + left / clip.rate, start + right / clip.rate)
        return self._encode_samples(samples)

    def _encode_samples(self, samples) -> list[float] | None:
        import numpy as np
        import torch

        if not np.any(np.abs(samples) > 0.0001):
            return None
        if self._inference is None:
            self._inference = self._load_model()
        waveform = torch.from_numpy(samples.copy()).unsqueeze(0)
        embedding = self._inference({"waveform": waveform, "sample_rate": self._ffmpeg.TARGET_SAMPLE_RATE})
        return embedding.reshape(-1).tolist()
# [SEMANTIC-END] ADAPTER:SPEAKER_EMBEDDING
