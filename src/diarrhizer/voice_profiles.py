"""Enrollment and identification from the audio of a finished job."""

import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from diarrhizer.adapters.speaker_embedding import EMBEDDING_MODEL, SpeakerEmbedding
from diarrhizer.artifacts import digest, job_write_lock
from diarrhizer.audio_formats import find_job_audio
from diarrhizer.export.speakers import normalize_speaker_id
from diarrhizer.pipeline.channels import remote_label_map
from diarrhizer.pipeline.settings import read_job_settings
from diarrhizer.projects import (
    JOB_FILE,
    job_context,
    participants,
    read_config,
    resolve_input,
    save_scope,
    scope_file,
)
from diarrhizer.transcript import MANUAL, SOURCE, load_transcript, speaker_id
from diarrhizer.utils import read_object

DIARIZATION = Path("diar/diarization.json")
RUN_METADATA = Path("meta/run.json")
MIN_CLIP_SECONDS = 3.0
MAX_CLIP_SECONDS = 8.0
MAX_CLIPS_PER_SPEAKER = 5
MAX_CLIP_ATTEMPTS = MAX_CLIPS_PER_SPEAKER * 3
MAX_REFERENCES = 8
MIN_SIMILARITY = 0.65
MIN_MARGIN = 0.08


def _unit(vector: list[float]) -> list[float]:
    length = math.hypot(*vector)
    return [value / length for value in vector] if math.isfinite(length) and length > 0 else []


# [SEMANTIC-BEGIN] VOICE:PROFILES
# @purpose: Keep confirmed voice references with the participants of the current team or results root
# @description: Update the roster and its bounded references in one atomic scope write under the
#   existing scope lock. Saving the same recording and label again replaces that reference. The
#   result screen and diarization use the same team, project or results-root scope for each job.
#   Keep optional recording identifiers and retained ranges alongside existing numeric samples.
#   Explicit time selections use separate keys. Never store a path or raw audio in the details.
# @inputs: scope, job, confirmed participant name and one embedding
# @outputs: named references tied to the exact embedding checkpoint
# @sideEffects: Reads job/scope metadata, writes scope settings on explicit enrollment
# @errors: OSError, ValueError for invalid settings or reference, RuntimeError if scope is busy
# @see: LIBRARY:SCOPES, ARTIFACTS:WRITE_LOCK, VOICE:JOB_SAMPLES, VOICE:MATCH_NAMES, DIARIZE:VOICE_PROFILES
def voice_profile_scope(job: Path) -> Path:
    project, team = job_context(job)
    return team or project or job.parent


def read_voice_profiles(directory: Path) -> dict:
    profiles = read_config(scope_file(directory)).get("voice_profiles", {})
    if not isinstance(profiles, dict):
        raise ValueError(f"{directory}: некорректный список голосовых профилей")  # noqa: TRY004 - invalid JSON value
    return profiles


def recording_identity(job: Path) -> str:
    run = read_object(job / RUN_METADATA)
    source = run.get("source_fingerprint")
    identity = read_config(job / JOB_FILE)
    recording = source.get("sha256") if isinstance(source, dict) else None
    recording = recording or identity.get("created_at") or str(job.resolve())
    return str(recording)


def save_voice_sample(directory: Path, job: Path, speaker: str, name: str, embedding: list[float],
                      *, details: dict | None = None) -> None:
    recording = recording_identity(job)
    info = {**(details or {}), "title": job.name, "speaker": speaker, "recording": digest(recording)}
    store_reference(directory, name, digest(f"{recording}\n{speaker}"), embedding, info)


def store_reference(directory: Path, name: str, key: str, embedding: list[float], info: dict) -> None:
    name = name.strip()
    vector = _unit(embedding)
    if not name or not vector:
        raise ValueError("Для голосового профиля нужны имя и разборчивый образец речи.")
    with job_write_lock(directory):
        if not directory.is_dir():
            raise FileNotFoundError("Папка команды больше недоступна.")
        profiles = read_voice_profiles(directory)
        profile = profiles.get(name, {})
        if not isinstance(profile, dict):
            raise ValueError(f"Некорректный голосовой профиль: {name}")  # noqa: TRY004 - invalid JSON value
        samples = profile.get("samples", {}) if profile.get("model") == EMBEDDING_MODEL else {}
        if not isinstance(samples, dict):
            raise ValueError(f"Некорректные образцы голосового профиля: {name}")  # noqa: TRY004 - invalid JSON value
        samples.pop(key, None)
        samples[key] = vector
        samples = dict(list(samples.items())[-MAX_REFERENCES:])
        details = profile.get("details", {})
        details = {k: v for k, v in details.items() if k in samples} if isinstance(details, dict) else {}
        details[key] = {**info, "saved": datetime.now().isoformat(timespec="seconds")}
        profiles[name] = {"model": EMBEDDING_MODEL, "samples": samples, "details": details}
        save_scope(directory, {"participants": [*participants(directory), name], "voice_profiles": profiles})
# [SEMANTIC-END] VOICE:PROFILES


def _intervals(segments: list, label) -> list[tuple[float, float, str | None]]:
    intervals = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        start, end = segment.get("start"), segment.get("end")
        if (type(start) in (int, float) and type(end) in (int, float)
                and math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            intervals.append((start, end, label(segment)))
    return intervals


def _exclusive_spans(intervals: list[tuple[float, float, str | None]]) -> dict:
    """Sweep interval boundaries, coalescing solo speech and overlap separately."""
    events = defaultdict(Counter)
    for start, end, speaker in intervals:
        events[start][speaker] += 1
        events[end][speaker] -= 1
    active = Counter()
    spans = defaultdict(list)
    previous = None
    for time, changes in sorted(events.items()):
        if active and previous is not None:
            speaker = next(iter(active)) if len(active) == 1 else None
            same_speaker = spans[speaker]
            if same_speaker and same_speaker[-1][1] == previous:
                same_speaker[-1] = (same_speaker[-1][0], time)
            else:
                same_speaker.append((previous, time))
        active.update(changes)
        for speaker in changes:
            if active[speaker] == 0:
                del active[speaker]
        previous = time
    return spans


# [SEMANTIC-BEGIN] VOICE:SOLO_SPANS
# @purpose: Isolate the time intervals usable as samples of each diarized voice
# @description: Sweep half-open intervals by speaker identity, coalescing adjacent spans. Concurrent
#   speech by distinct labels is retained under None so callers can skip or mask it. For manual
#   labels keep only intersections with single-voice regions, preserving both sets of boundaries.
# @inputs: diarization segments
# @outputs: exclusive spans by canonical speaker label and overlapping spans under None
# @see: VOICE:JOB_SAMPLES, DIARIZE:VOICE_PROFILES
def solo_diarization_spans(segments: list) -> dict:
    return _exclusive_spans(_intervals(
        segments, lambda seg: normalize_speaker_id(seg.get("speaker") or seg.get("speaker_id") or "Speaker_00"),
    ))


def _manual_solo_spans(turns: dict, diarized: dict) -> dict:
    speech = sorted(span for label, spans in diarized.items() if label is not None for span in spans)
    edited = sorted((a, b, label) for label, spans in turns.items() if label is not None for a, b in spans)
    result = defaultdict(list)
    index = 0
    for start, end, label in edited:
        while index < len(speech) and speech[index][1] <= start:
            index += 1
        for i in range(index, len(speech)):
            left, right = speech[i]
            if left >= end:
                break
            result[label].append((max(start, left), min(end, right)))
    return result
# [SEMANTIC-END] VOICE:SOLO_SPANS


def _clips(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    clips = []
    for start, end in sorted(spans, key=lambda span: span[0] - span[1]):
        while end - start >= MIN_CLIP_SECONDS - 1e-9:
            duration = min(end - start, MAX_CLIP_SECONDS)
            clips.append((start, duration))
            if len(clips) == MAX_CLIP_ATTEMPTS:
                return clips
            start += duration
    return clips


def _audio_for_channel(job: Path, channel: str, meta: dict) -> Path | None:
    audio = find_job_audio(job, f"_{channel}" if channel else "")
    if audio is not None or channel:
        return audio
    source = meta.get("input_path")
    if isinstance(source, str) and source:
        path = resolve_input(job, source)
        if path.is_file():
            return path
    return None


# [SEMANTIC-BEGIN] VOICE:JOB_SAMPLES
# @purpose: Extract comparable references for the labels visible in a finished result
# @description: Use actual solo turns on the diarized source, sharing the remote label mapping
#   with merge. Intersect manual changes with solo speech. Only isolated, undiarized channels
#   use transcript intervals alone. Filter pauses on every source and retry rejected candidates.
# @inputs: job path and requested speaker IDs
# @outputs: one normalized embedding per speaker, optional source ranges and a read-only revision check
# @sideEffects: Reads artifacts and decodes bounded excerpts; WeSpeaker can populate the model cache
# @errors: OSError, ValueError for unusable artifacts, RuntimeError for inference failures
# @see: READ:CURRENT_TRANSCRIPT, VOICE:SOLO_SPANS, AUDIO:CHANNEL_MODE, ADAPTER:SPEAKER_EMBEDDING
def voice_job_revision(job: Path) -> tuple:
    revision = []
    for artifact in (DIARIZATION, SOURCE, MANUAL, RUN_METADATA):
        try:
            stat = (job / artifact).stat()
        except FileNotFoundError:
            revision.append(None)
        else:
            revision.append((stat.st_mtime_ns, stat.st_size))
    return tuple(revision)


def collect_voice_embeddings(job: Path, speakers: list[str], *, details: dict | None = None) -> dict[str, list[float]]:
    diar_path = job / DIARIZATION
    if not diar_path.is_file():
        raise FileNotFoundError("Сначала выполните диаризацию этого звонка.")
    diar_segments = read_object(diar_path).get("segments", [])
    if not isinstance(diar_segments, list):
        raise ValueError("Некорректные интервалы диаризации.")  # noqa: TRY004 - invalid JSON value
    diar_spans = solo_diarization_spans(diar_segments)
    meta = read_object(job / RUN_METADATA)
    settings = read_job_settings(job, meta, include_speakers=False)
    split = settings.get("channel_mode") == "me-others"
    transcript = load_transcript(job)
    turns = transcript.segments
    if not split and transcript.manual is None:
        per_channel = {"": diar_spans}
    else:
        my_channel = settings.get("my_channel", "left")
        other_channel = "right" if my_channel == "left" else "left"
        grouped = defaultdict(list)
        for turn in turns:
            channel = ""
            if split:
                channel = turn.get("channel")
                if channel not in ("left", "right"):
                    channel = my_channel if speaker_id(turn) == "Speaker_00" else other_channel
            grouped[channel].append(turn)
        per_channel = {channel: _exclusive_spans(_intervals(items, speaker_id))
                       for channel, items in grouped.items()}
        if not (split and settings.get("one_on_one")):
            channel = other_channel if split else ""
            if transcript.manual is not None:
                per_channel[channel] = _manual_solo_spans(per_channel.get(channel, {}), diar_spans)
            else:
                labels = remote_label_map(diar_segments)
                per_channel[channel] = {label: diar_spans.get(raw, []) for raw, label in labels.items()}

    audio = {channel: _audio_for_channel(job, channel, meta) for channel in per_channel}
    if per_channel and not any(audio.values()):
        raise FileNotFoundError("Аудио для голосовых профилей отсутствует. Для раздельных голосов нужны сохранённые источники.")

    encoder = None
    embeddings = {}
    for speaker in speakers:
        options = [(path, _clips(per_channel[channel].get(speaker, [])), channel)
                   for channel, path in audio.items() if path is not None]
        if not options:
            continue
        path, clips, channel = max(options, key=lambda option: sum(d for _, d in option[1][:MAX_CLIPS_PER_SPEAKER]))
        vectors = []
        ranges = []
        for start, duration in clips:
            if encoder is None:
                encoder = SpeakerEmbedding()
            vector = encoder.encode(path, start, duration, min_speech=MIN_CLIP_SECONDS)
            if vector:
                vectors.append(vector)
                if details is not None and encoder.last_speech:
                    ranges.append(encoder.last_speech)
                if len(vectors) == MAX_CLIPS_PER_SPEAKER:
                    break
        if average := mean_voice(vectors):
            embeddings[speaker] = average
            if details is not None:
                details[speaker] = {"channel": channel, "ranges": ranges}
    return embeddings
# [SEMANTIC-END] VOICE:JOB_SAMPLES


# [SEMANTIC-BEGIN] VOICE:MATCH_NAMES
# @purpose: Suggest a known name when the voice match is strong and unambiguous
# @description: Compare unit vectors from the same checkpoint by cosine similarity, using the
#   best reference per name. Pool unit vectors with equal weights for profiles and in-call checks.
#   Apply both a minimum similarity and a gap to the second name. Return
#   the best score on abstention so diarization can distinguish ambiguity from a weak match.
# @inputs: job embeddings and profiles in its scope
# @outputs: suggested names and similarity scores keyed by job speaker ID
# @see: VOICE:PROFILES, VOICE:JOB_SAMPLES, GUI:RESULT_SCREEN, DIARIZE:VOICE_PROFILES, DIARIZE:SHORT_TURNS
def mean_voice(vectors: list[list[float]]) -> list[float]:
    units = [unit for vector in vectors if (unit := _unit(vector))]
    return _unit([sum(values) for values in zip(*units, strict=True)])


def voice_references(profiles: dict) -> dict[str, list[list[float]]]:
    references = {}
    for name, profile in profiles.items():
        if not isinstance(profile, dict) or profile.get("model") != EMBEDDING_MODEL:
            continue
        samples = profile.get("samples")
        if not isinstance(samples, dict):
            continue
        vectors = [_unit(sample) for sample in samples.values()
                   if isinstance(sample, list) and all(type(value) in (float, int) for value in sample)]
        if usable := [vector for vector in vectors if vector]:
            references[name] = usable
    return references


def compare_voice(
    embedding: list[float], references: dict[str, list[list[float]]], *,
    min_similarity: float = MIN_SIMILARITY, min_margin: float = MIN_MARGIN,
) -> tuple[str | None, float | None]:
    vector = _unit(embedding)
    ranked = []
    for name, samples in references.items():
        similarities = [sum(a * b for a, b in zip(vector, sample)) for sample in samples
                        if len(vector) == len(sample)]
        if similarities:
            ranked.append((max(similarities), name))
    ranked.sort(reverse=True)
    if not ranked:
        return None, None
    score, name = ranked[0]
    if score < min_similarity or (len(ranked) > 1 and score - ranked[1][0] < min_margin):
        return None, score
    return name, min(1.0, score)


def suggest_voice_names(embeddings: dict[str, list[float]], profiles: dict) -> dict:
    references = voice_references(profiles)
    matches = {}
    for speaker, embedding in embeddings.items():
        name, score = compare_voice(embedding, references)
        if name is not None:
            matches[speaker] = {"name": name, "score": score}
    return matches
# [SEMANTIC-END] VOICE:MATCH_NAMES
