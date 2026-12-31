"""Inspect voice profiles on a recording without rewriting its transcript or diarization."""

import math
from bisect import bisect_left, bisect_right
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from diarrhizer.adapters.speaker_embedding import SpeakerEmbedding
from diarrhizer.artifacts import digest, job_write_lock
from diarrhizer.members import roster
from diarrhizer.pipeline.settings import read_job_settings
from diarrhizer.pipeline.voice_refinement import _windows
from diarrhizer.utils import read_object
from diarrhizer.voice_profiles import (
    DIARIZATION,
    MAX_CLIPS_PER_SPEAKER,
    MIN_CLIP_SECONDS,
    RUN_METADATA,
    _audio_for_channel,
    _clips,
    compare_voice,
    mean_voice,
    recording_identity,
    solo_diarization_spans,
    store_reference,
    voice_job_revision,
)


# [SEMANTIC-BEGIN] VOICE:RECORDING
# @purpose: Bind selection, playback and scoring to the same recording and audio stream
# @description: Prefer saved separate sources for multichannel jobs. Use diarization only on
#   the source it describes. References carry opaque recording IDs and exact retained times.
# @inputs: optional job and channel or a local media file with one-based stream number
# @outputs: available sources, source revision and solo intervals or None for unannotated audio
# @sideEffects: Reads job metadata and file stats
# @see: VOICE:PROFILES, VOICE:JOB_SAMPLES, VOICE:SOLO_SPANS
@dataclass(frozen=True)
class Recording:
    path: Path
    job: Path | None = None
    channel: str = ""
    label: str = ""
    diarized: bool = False
    track: int = 1

    def revision(self):
        stat = self.path.stat()
        return stat.st_size, stat.st_mtime_ns, voice_job_revision(self.job) if self.job else None

    def identity(self):
        if self.job:
            return digest(recording_identity(self.job))
        return digest(f"{self.path.name}|{self.revision()}")

    def spans(self):
        if not self.job or not self.diarized or not (self.job / DIARIZATION).is_file():
            return None
        segments = read_object(self.job / DIARIZATION).get("segments", [])
        if not isinstance(segments, list):
            raise ValueError("Некорректная разметка записи.")  # noqa: TRY004 - invalid JSON value
        return solo_diarization_spans(segments) if segments else None


def job_recordings(job: Path) -> list[Recording]:
    meta = read_object(job / RUN_METADATA)
    settings = read_job_settings(job, meta, include_speakers=False)
    if settings.get("channel_mode") != "me-others":
        audio = _audio_for_channel(job, "", meta)
        return [Recording(audio, job, "", "Запись", True)] if audio else []
    me = settings.get("my_channel", "left")
    other = "right" if me == "left" else "left"
    result = []
    for channel in (other, me):
        audio = _audio_for_channel(job, channel, meta)
        if not audio:
            continue
        label = "Я" if channel == me else "Собеседники"
        if settings.get("channel_source") == "tracks":
            track = settings.get("my_track" if channel == me else "others_track")
            label += f" · дорожка {track}"
        result.append(Recording(audio, job, channel, label, channel == other and not settings.get("one_on_one")))
    return result
# [SEMANTIC-END] VOICE:RECORDING


# [SEMANTIC-BEGIN] VOICE:INTERVAL
# @purpose: Enroll only clean, explicitly selected speech and reject stale analyses
# @description: Clip solo regions before extracting speech. Never join across a pause or mix
#   different diarized speakers. A stable interval key replaces a repeated selection only.
# @inputs: source, bounds in seconds, profile name, recording and roster revisions
# @outputs: normalized embedding and retained intervals for listening
# @sideEffects: Model inference in worker, explicit scope write after verification
# @errors: ValueError when selection is unsuitable, source or participants changed
# @see: VOICE:RECORDING, VOICE:CLEAN_SAMPLE, LIBRARY:MEMBERS
def analyze_interval(recording: Recording, start: float, end: float) -> tuple[list, list]:
    if not (0 <= start < end and math.isfinite(end)) or end - start < MIN_CLIP_SECONDS - 1e-9:
        raise ValueError("Выделите не менее трёх секунд речи одного человека.")
    spans = recording.spans()
    eligible = [(start, end)]
    if spans is not None:
        parts = [(label, max(start, a), min(end, b)) for label, ranges in spans.items()
                 if label is not None for a, b in ranges if a < end and b > start]
        if len({label for label, _, _ in parts}) > 1:
            raise ValueError("В выделении несколько спикеров. Уточните границы реплики.")
        eligible = [(a, b) for _, a, b in parts]
    encoder = SpeakerEmbedding(track=recording.track)
    vectors, retained = [], []
    for a, duration in _clips(eligible):
        vector = encoder.encode(recording.path, a, duration, min_speech=MIN_CLIP_SECONDS)
        if vector and encoder.last_speech:
            vectors.append(vector)
            retained.append(encoder.last_speech)
            if len(vectors) == MAX_CLIPS_PER_SPEAKER:
                break
    if not vectors:
        raise ValueError("Нет трёх секунд непрерывной речи без длинных пауз и отмеченных наложений.")
    return mean_voice(vectors), sorted(retained)


def save_interval(scope, name, recording, start, end, result, revision, expected):
    vector, ranges = result
    source_lock = job_write_lock(recording.job) if recording.job else nullcontext()
    with source_lock, job_write_lock(scope):
        if revision != recording.revision() or expected != roster(scope):
            raise ValueError("Запись или список участников изменились. Повторите анализ.")
        token = recording.identity()
        info = {"recording": token, "title": recording.job.name if recording.job else recording.path.name,
                "external": recording.job is None, "channel": recording.channel, "track": recording.track,
                "ranges": ranges, "selection": [start, end]}
        key = digest(f"interval|{token}|{recording.channel}|{recording.track}|{start:.3f}|{end:.3f}")
        store_reference(scope, name, key, vector, info)
# [SEMANTIC-END] VOICE:INTERVAL


# [SEMANTIC-BEGIN] VOICE:TIMELINE
# @purpose: Compare several participants on the same acoustic windows without assigning speakers
# @description: Each usable window is encoded once. Score each name independently. A highlighted
#   winner also needs the normal lead over the runner-up. Leave silence and known overlaps blank.
#   For a transcript recheck, separate adjacent phrases before scoring and limit the
#   duration of a comparison so a speaker change inside one long turn can be detected.
# @inputs: source, duration, compatible profile vectors, optional progress callback and phrase cuts
# @outputs: chronological start/end, per-name cosine scores and optional leading name
# @sideEffects: Local FFmpeg and model inference only. Never writes a job or profile.
# @see: VOICE:RECORDING, DIARIZE:CALL_VOICES, VOICE:MATCH_NAMES
def _recheck_windows(ranges, cuts):
    for start, end in ranges:
        for cut in cuts[bisect_left(cuts, start + 1):bisect_right(cuts, end - 1)] + [end]:
            if cut - start < 1:
                continue
            count = math.ceil((cut - start) / MIN_CLIP_SECONDS)
            step = (cut - start) / count
            for i in range(count):
                yield start + i * step, start + (i + 1) * step if i + 1 < count else cut
            start = cut


def compare_recording(recording: Recording, duration: float, references: dict, progress=None, *, cuts=None) -> list:
    if not references or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Для сравнения нужны запись и хотя бы один голосовой профиль.")
    spans = recording.spans()
    ranges = ([(0, duration)] if spans is None else
              sorted((a, min(b, duration)) for label, parts in spans.items() if label is not None for a, b in parts))
    planned = _windows(ranges) if cuts is None else _recheck_windows(ranges, sorted(cuts))
    windows = [(a, b) for a, b in planned if b - a >= 1]
    encoder = SpeakerEmbedding(track=recording.track)
    rows = []
    for i, (start, end) in enumerate(windows, 1):
        clip = encoder.excerpt(recording.path, start, end - start)
        speech = clip.speech() if clip else None
        vector = speech.encode() if speech else None
        if vector:
            scores = {name: compare_voice(vector, {name: samples})[1] for name, samples in references.items()}
            winner, _ = compare_voice(vector, references)
            rows.append((speech.start, min(end, speech.start + speech.duration), scores, winner))
        if progress and (i == 1 or i % 5 == 0 or i == len(windows)):
            progress(i, len(windows))
    return rows
# [SEMANTIC-END] VOICE:TIMELINE
