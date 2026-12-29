"""Refine diarization intervals using the job's enrolled voice profiles."""

import json
import logging
import math
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import chain, count
from pathlib import Path

from diarrhizer.adapters.speaker_embedding import EMBEDDING_MODEL, SpeakerEmbedding
from diarrhizer.artifacts import digest
from diarrhizer.export.speakers import normalize_speaker_id
from diarrhizer.pipeline.cache import is_stale
from diarrhizer.pipeline.voice_stability import verify_window
from diarrhizer.transcript import SOURCE
from diarrhizer.utils import read_object
from diarrhizer.voice_profiles import (
    DIARIZATION,
    MIN_CLIP_SECONDS,
    MIN_MARGIN,
    MIN_SIMILARITY,
    compare_voice,
    mean_voice,
    read_voice_profiles,
    solo_diarization_spans,
    voice_profile_scope,
    voice_references,
)

logger = logging.getLogger(__name__)
REFINEMENT_VERSION = 6
MIN_WINDOW_SECONDS = 0.65
MIN_EVIDENCE_SECONDS = 1.0
SHORT_MARGIN = 0.12
MIN_LOCAL_SIMILARITY = 0.60
MIN_UNFAMILIAR_SECONDS = 2.0
UNFAMILIAR_SCORE = MIN_SIMILARITY - MIN_MARGIN
RECHECK_FLOOR = 0.50
MIN_STRICT_EXAMPLES = 3
MAX_NEIGHBOR_GAP = 3.0


# [SEMANTIC-BEGIN] DIARIZE:VOICE_REFERENCES
# @purpose: Identify the compatible reference set for a job and its diarization cache
# @description: Scope and checkpoint selection match the voice editor. The key covers the actual
#   reference vectors and refinement version. Empty reference sets use the legacy cache path.
# @inputs: job directory or prepared references
# @outputs: prepared references by name, or a cache key for a nonempty reference set
# @see: VOICE:PROFILES, VOICE:MATCH_NAMES, STAGE:DIARIZE
def job_voice_references(job: Path) -> dict[str, list[list[float]]]:
    return voice_references(read_voice_profiles(voice_profile_scope(job)))


def voice_reference_key(references: dict) -> str | None:
    if references:
        return digest(json.dumps([REFINEMENT_VERSION, EMBEDDING_MODEL, references], sort_keys=True))
    return None
# [SEMANTIC-END] DIARIZE:VOICE_REFERENCES


@dataclass(frozen=True)
class _Window:
    start: float
    end: float
    name: str | None
    score: float | None
    embedding: list[float] | None = None


def _windows(spans):
    for start, end in spans:
        if end - start < MIN_WINDOW_SECONDS:
            continue
        size = max(1, int((end - start) / MIN_CLIP_SECONDS))
        previous = start
        for index in range(1, size + 1):
            boundary = start + (end - start) * index / size if index < size else end
            yield previous, boundary
            previous = boundary


# [SEMANTIC-BEGIN] DIARIZE:CALL_VOICES
# @purpose: Confirm a saved voice across original labels without learning from recovered speech
# @description: Pool only first-pass strict solo matches. Three seconds confirm a name. Require
#   at least two windows to build a mean for checking other replies.
# @inputs: first-pass windows for one original label or the entire call
# @outputs: fixed groups of strict samples and their normalized means
# @see: DIARIZE:VOICE_PROFILES, DIARIZE:SHORT_TURNS, VOICE:MATCH_NAMES
@dataclass(frozen=True)
class _Voices:
    groups: dict[str, list[_Window]]
    means: dict[str, list[list[float]]]


def _confirmed_voices(windows: Iterable[_Window]) -> _Voices:
    samples = defaultdict(list)
    for window in windows:
        if window.name and window.embedding:
            samples[window.name].append(window)
    confirmed = {name: group for name, group in samples.items()
                 if sum(w.end - w.start for w in group) >= MIN_CLIP_SECONDS}
    means = {name: [mean_voice([w.embedding for w in group])]
             for name, group in confirmed.items() if len(group) >= 2}
    return _Voices(confirmed, means)
# [SEMANTIC-END] DIARIZE:CALL_VOICES


# [SEMANTIC-BEGIN] DIARIZE:SHORT_TURNS
# @purpose: Check a brief reply against both saved profiles and confirmed voices in this call
# @description: Prefer a match inside the original label. Retry misses against frozen call means.
#   Exclude the tested window from its own mean. Require a stronger match for a voice not yet
#   confirmed in this label, a lone candidate or a subsecond reply. Both comparisons need a clear lead.
# @inputs: original solo window, saved references, confirmed voices and original label evidence
# @outputs: a corroborated name or None
# @see: VOICE:MATCH_NAMES, DIARIZE:CALL_VOICES, DIARIZE:VOICE_PROFILES
def _short_match(window: _Window, references: dict, voices: _Voices, *, local: _Voices | None = None) -> str | None:
    means = voices.means
    duration = window.end - window.start
    if (not means or not window.embedding or duration >= MIN_CLIP_SECONDS
            or window.score is None or window.score < UNFAMILIAR_SCORE):
        return None
    subsecond = duration < MIN_EVIDENCE_SECONDS
    name, _ = compare_voice(window.embedding, references, min_margin=SHORT_MARGIN,
                            min_similarity=MIN_SIMILARITY if subsecond else UNFAMILIAR_SCORE)
    if name not in means:
        return None
    if window.name == name:
        # This strict match helped form the call mean but fell short inside its own label.
        others = [w.embedding for w in voices.groups[name] if w is not window]
        means = {**means, name: [mean_voice(others)]}
    strict = subsecond or len(means) == 1 or (local is not None and name not in local.groups)
    check, _ = compare_voice(window.embedding, means, min_margin=SHORT_MARGIN,
                             min_similarity=MIN_SIMILARITY if strict else MIN_LOCAL_SIMILARITY)
    return name if check == name else None
# [SEMANTIC-END] DIARIZE:SHORT_TURNS


# [SEMANTIC-BEGIN] DIARIZE:RECHECK
# @purpose: Recover difficult solo speech using independent checks of the same interval
# @description: Require one locally confirmed voice and three strict examples. Compare full
#   speech to saved, local and call voices. Check long windows against individual examples,
#   short ones against a second encoding of the center. Neither pass changes the evidence.
# @inputs: missed solo window, original strict groups, references and the job's audio encoder
# @outputs: accepted name or an unconfirmed candidate eligible for neighbor review
# @sideEffects: Decodes selected short solo excerpts again on the same audio source
# @see: DIARIZE:CALL_VOICES, ADAPTER:SPEAKER_EMBEDDING, DIARIZE:NEIGHBOR
def _agreement(vector: list[float], name: str, references: dict, local: _Voices,
               call: _Voices) -> tuple[float, float] | None:
    saved, score = compare_voice(vector, references, min_similarity=RECHECK_FLOOR, min_margin=SHORT_MARGIN)
    if saved != name:
        return None
    global_name, global_score = compare_voice(vector, call.means, min_similarity=RECHECK_FLOOR,
                                              min_margin=SHORT_MARGIN)
    local_name, local_score = compare_voice(vector, local.means, min_similarity=RECHECK_FLOOR)
    if global_name == local_name == name:
        return score, min(local_score, global_score)
    return None


def _supported_by_examples(vector: list[float], examples: list[_Window]) -> bool:
    unit = mean_voice([vector])
    votes = 0
    for example in examples:
        sample = mean_voice([example.embedding])
        if len(sample) == len(unit) and sum(x * y for x, y in zip(unit, sample)) >= MIN_SIMILARITY:
            votes += 1
            if votes >= MIN_STRICT_EXAMPLES:
                return True
    return False


def _recheck(window: _Window, references: dict, local: _Voices, call: _Voices,
             encoder: SpeakerEmbedding, audio: Path) -> tuple[str | None, str | None]:
    duration = window.end - window.start
    if (window.name or not window.embedding or window.score is None or window.score < RECHECK_FLOOR
            or duration < MIN_EVIDENCE_SECONDS or len(local.groups) != 1):
        return None, None
    name, examples = next(iter(local.groups.items()))
    if len(examples) < MIN_STRICT_EXAMPLES:
        return None, None
    full = _agreement(window.embedding, name, references, local, call)
    if full is None:
        return None, None
    saved, support = full
    if duration >= MIN_CLIP_SECONDS:
        if (saved >= UNFAMILIAR_SCORE and support >= MIN_SIMILARITY
                and _supported_by_examples(window.embedding, examples)):
            return name, None
        return None, None

    if duration * 0.8 >= MIN_EVIDENCE_SECONDS and support >= MIN_LOCAL_SIMILARITY:
        center = encoder.encode(audio, window.start, duration, center=True)
        middle = _agreement(center or [], name, references, local, call)
        if (middle and middle[1] >= MIN_SIMILARITY
                and (middle[0] >= UNFAMILIAR_SCORE or support >= MIN_SIMILARITY)):
            return name, None
    return None, name if max(saved, support) >= MIN_LOCAL_SIMILARITY else None
# [SEMANTIC-END] DIARIZE:RECHECK


# [SEMANTIC-BEGIN] DIARIZE:NEIGHBOR
# @purpose: Flag a missed reply for listening without inferring speaker identity from adjacency
# @description: Check the immediate strict matches on both sides. Even an unencoded interruption
#   or overlap blocks a hint. Never feed these candidates into recognition or label proposals.
# @inputs: original label windows, candidate index and name, exclusive spans including overlaps
# @outputs: whether to offer manual review of this time range
# @see: DIARIZE:RECHECK, DIARIZE:VOICE_SUGGESTIONS
def _strict_neighbors(windows: list[_Window], index: int, name: str, speaker: str, spans: dict) -> bool:
    if index == 0 or index + 1 == len(windows):
        return False
    left, window, right = windows[index - 1:index + 2]
    if (left.name != name or right.name != name or window.start - left.end > MAX_NEIGHBOR_GAP
            or right.start - window.end > MAX_NEIGHBOR_GAP):
        return False
    return not any(end > left.end and start < right.start for label, ranges in spans.items()
                   if label != speaker for start, end in ranges)
# [SEMANTIC-END] DIARIZE:NEIGHBOR


def _recognized_runs(windows: list[_Window], recovered: dict[float, _Window]) -> list[_Window]:
    """Coalesce equal matches and place a change inside one bracketed ambiguous window."""
    runs = []
    for index, window in enumerate(windows):
        recognized = [window] if window.name else []
        if (not recognized and window.score is not None and window.score >= UNFAMILIAR_SCORE
                and 0 < index < len(windows) - 1):
            before, after = windows[index - 1], windows[index + 1]
            # Only locate an A-to-B boundary inside a continuous turn. Equal neighbors
            # cannot supply the identity of an otherwise unrecognized window.
            if (before.name and after.name and before.name != after.name
                    and before.end == window.start and window.end == after.start):
                middle = (window.start + window.end) / 2
                recognized = [_Window(window.start, middle, before.name, before.score),
                              _Window(middle, window.end, after.name, after.score)]
        # Call-wide matches cannot extend into ambiguous neighbors or replace earlier decisions.
        if not recognized and window.start in recovered:
            recognized = [recovered[window.start]]
        for match in recognized:
            if runs and runs[-1].end == match.start and runs[-1].name == match.name:
                last = runs[-1]
                runs[-1] = _Window(last.start, match.end, match.name, min(last.score, match.score))
            else:
                runs.append(match)
    return runs


def _turn_pieces(turn: dict, runs: list[_Window], ends: list[float]):
    start, end = turn["start"], turn["end"]
    cursor = start
    for index in range(bisect_right(ends, start), len(runs)):
        run = runs[index]
        if run.start >= end:
            break
        left, right = max(cursor, run.start), min(end, run.end)
        if right <= left:
            continue
        if cursor < left:
            yield {**turn, "start": cursor, "end": left}, None
        yield {**turn, "start": left, "end": right}, run.name
        cursor = right
    if cursor < end:
        yield {**turn, "start": cursor, "end": end}, None


def _apply_splits(segments: list[dict], splits: dict, suggestions: dict, named_ids: dict) -> list[dict]:
    if not splits:
        return segments
    parts = []
    labels = set()
    reserved = set()
    for turn in segments:
        speaker = normalize_speaker_id(turn.get("speaker", "Speaker_00"))
        labels.add(speaker)
        if speaker in splits and turn["start"] < turn["end"]:
            runs, ends, _ = splits[speaker]
            for piece, name in _turn_pieces(turn, runs, ends):
                parts.append((speaker, piece, name))
                if name is None:
                    reserved.add(speaker)
        else:
            parts.append((speaker, turn, None))
            reserved.add(speaker)

    ids = (f"Speaker_{number:02d}" for number in count())
    free_ids = (label for label in ids if label not in labels)
    refined = []
    for speaker, turn, name in parts:
        if name is not None:
            key = (speaker, name)
            if key not in named_ids:
                label = speaker if speaker not in reserved else next(free_ids)
                reserved.add(speaker)
                named_ids[key] = label
                suggestions[label] = {"name": name, "score": splits[speaker][2][name]}
            turn = {**turn, "speaker": named_ids[key]}
        refined.append(turn)
    return sorted(refined, key=lambda turn: turn["start"])


# [SEMANTIC-BEGIN] DIARIZE:GUARD
# @purpose: Keep a reversible source interval under each late acoustic correction
# @description: Reuse the established ID for the same name and original label. Keep the
#   pre-check turn on its first piece so merge can restore exact phrase and gap behavior.
# @inputs: existing splits, verified intervals, speaker IDs and proposals
# @outputs: split audio turns and a target ID on each verified interval
# @see: DIARIZE:STABILITY, MERGE:VOICE_PROPOSALS, AUDIO:CHANNEL_MODE
def _verified_splits(segments, verified, named_ids, suggestions):
    if not verified:
        return segments
    labels = {normalize_speaker_id(t["speaker"]) for t in segments}
    ids = (f"Speaker_{i:02d}" for i in count())
    available = (label for label in ids if label not in labels)
    runs = defaultdict(list)
    for item in sorted(verified, key=lambda r: r["start"]):
        key = (item["speaker"], item["name"])
        if key not in named_ids:
            named_ids[key] = next(available)
            suggestions[named_ids[key]] = {"name": item["name"], "score": item["score"]}
        item["target"] = named_ids[key]
        runs[item["speaker"]].append(_Window(item["start"], item["end"], item["target"], item["score"]))
    ends = {speaker: [w.end for w in group] for speaker, group in runs.items()}
    result = []
    for turn in segments:
        speaker = normalize_speaker_id(turn["speaker"])
        if speaker not in runs:
            result.append(turn)
            continue
        parts = list(_turn_pieces(turn, runs[speaker], ends[speaker]))
        if not any(target for _, target in parts):
            result.append(turn)
            continue
        for i, (part, target) in enumerate(parts):
            result.append({**part, "speaker": target or speaker, "voice_base": turn if i == 0 else None})
    return sorted(result, key=lambda t: t["start"])
# [SEMANTIC-END] DIARIZE:GUARD


# [SEMANTIC-BEGIN] DIARIZE:VOICE_PROFILES
# @purpose: Split an existing diarization label at sustained changes in enrolled voice identity
# @description: Establish voices from strict solo windows of at least one second. Keep label-local
#   decisions first, then recheck misses against fixed evidence. Keep unknowns and overlaps.
#   Only try boundary checks on remaining misses. Neighbor and uncertain acoustic hints
#   never change audio labels or vote in another comparison.
# @inputs: pyannote intervals, audio source, references, optional review and verification lists
# @outputs: revised intervals, speaker proposals and optional time-specific decisions
# @sideEffects: Decodes audio windows and loads WeSpeaker locally once for the job
# @errors: Adapter errors escape so the stage can keep the complete baseline result
# @see: STAGE:DIARIZE, VOICE:SOLO_SPANS, DIARIZE:CALL_VOICES, ADAPTER:SPEAKER_EMBEDDING, DIARIZE:SHORT_TURNS
def refine_diarization(segments: list[dict], audio: Path, references: dict, *,
                       review: list[dict] | None = None, verified: list[dict] | None = None) -> tuple[list[dict], dict]:
    spans = solo_diarization_spans(segments)
    planned = sorted((start, end, speaker) for speaker, ranges in spans.items() if speaker is not None
                     for start, end in _windows(ranges))
    if not planned or not references:
        return segments, {}

    extra = {"stage": "diarize"}
    logger.info("Comparing voice profiles on %d solo windows", len(planned), extra=extra)
    encoder = SpeakerEmbedding()
    evidence = defaultdict(list)
    for index, (start, end, speaker) in enumerate(planned, 1):
        embedding = encoder.encode(audio, start, end - start)
        name, score = compare_voice(embedding or [], references)
        if end - start < MIN_EVIDENCE_SECONDS:
            name = None
        evidence[speaker].append(_Window(start, end, name, score, embedding))
        if index % 20 == 0:
            logger.info("Compared %d/%d voice windows", index, len(planned), extra=extra)

    call = _confirmed_voices(chain.from_iterable(evidence.values()))
    suggestions = {}
    splits = {}
    pending = []
    for speaker, windows in evidence.items():
        local = _confirmed_voices(windows)
        if not local.groups and not call.means:
            continue
        scores = {name: min(w.score for w in group) for name, group in local.groups.items()}
        recovered = {}
        checked = []
        for index, window in enumerate(windows):
            if window.name not in local.groups:
                name = _short_match(window, references, local)
                if not name and (match := _short_match(window, references, call, local=local)):
                    recovered[window.start] = replace(window, name=match)
                    if match not in local.groups:
                        scores[match] = min(scores.get(match, 1.0), window.score)
                elif not name:
                    accepted, candidate = _recheck(window, references, local, call, encoder, audio)
                    if accepted:
                        recovered[window.start] = replace(window, name=accepted)
                    elif (not window.name and window.embedding and window.score is not None
                          and window.score >= .40 and window.end - window.start >= MIN_EVIDENCE_SECONDS):
                        neighbor = candidate and _strict_neighbors(windows, index, candidate, speaker, spans)
                        pending.append((speaker, window, local, candidate if neighbor else None))
                window = replace(window, name=name)
            checked.append(window)
        if not scores:
            continue
        unfamiliar_seconds = sum(window.end - window.start for window in windows
                                 if window.end - window.start >= MIN_EVIDENCE_SECONDS
                                 and window.score is not None and window.score < UNFAMILIAR_SCORE)
        if recovered or len(scores) > 1 or unfamiliar_seconds >= MIN_UNFAMILIAR_SECONDS:
            runs = _recognized_runs(checked, recovered)
            splits[speaker] = (runs, [run.end for run in runs], scores)
        elif all(window.name or window.score is None for window in checked):
            name, score = next(iter(scores.items()))
            suggestions[speaker] = {"name": name, "score": score}
    named_ids = {}
    baseline = _apply_splits(segments, splits, suggestions, named_ids)
    corrections = []
    for speaker, window, local, neighbor in sorted(pending, key=lambda p: p[1].start):
        # A continuous A-to-B transition may already have covered this window.
        if speaker in suggestions:
            continue
        if speaker in splits:
            runs, ends, _ = splits[speaker]
            i = bisect_right(ends, window.start)
            if i < len(runs) and runs[i].start < window.end:
                continue
        if neighbor:
            if review is not None:
                review.append({"speaker": speaker, "start": window.start, "end": window.end,
                               "name": neighbor, "score": window.score, "reason": "neighbors"})
            continue
        if not call.means:
            continue
        decision = verify_window(window, references, local, call, encoder, audio)
        if decision:
            automatic, item = decision
            item["speaker"] = speaker
            if automatic:
                corrections.append(item)
            elif review is not None:
                review.append(item)
    result = _verified_splits(baseline, corrections, named_ids, suggestions)
    if verified is not None:
        verified.extend(corrections)
    return result, suggestions
# [SEMANTIC-END] DIARIZE:VOICE_PROFILES


# [SEMANTIC-BEGIN] DIARIZE:VOICE_SUGGESTIONS
# @purpose: Offer names derived during the same diarization that produced the displayed transcript
# @description: Read proposals from the merged artifact after checking its source and current team
#   references. Per-interval hints have a separate reader and never enter the name editor.
# @inputs: current job directory
# @outputs: proposed names by merged speaker ID or time-ordered intervals for manual review
# @see: STAGE:MERGE, DIARIZE:VOICE_REFERENCES, GUI:RESULT_SCREEN
def _current_proposals(job: Path) -> dict:
    merged = job / SOURCE
    diarization = job / DIARIZATION
    if not diarization.is_file() or is_stale(outputs=[merged], inputs=[diarization]):
        return {}
    metadata = read_object(merged).get("metadata") or {}
    proposals = metadata.get("voice_suggestions") if isinstance(metadata, dict) else None
    if not isinstance(proposals, dict) or not proposals.get("reference_key"):
        return {}
    if proposals["reference_key"] != voice_reference_key(job_voice_references(job)):
        return {}
    return proposals


def read_refined_voice_suggestions(job: Path) -> dict:
    matches = _current_proposals(job).get("matches")
    if not isinstance(matches, dict):
        return {}
    return {speaker: match for speaker, match in matches.items()
            if isinstance(match, dict) and isinstance(match.get("name"), str) and match["name"].strip()
            and type(match.get("score")) in (int, float) and math.isfinite(match["score"])}


def read_voice_reviews(job: Path) -> list[dict]:
    review = _current_proposals(job).get("review")
    if not isinstance(review, list):
        return []
    return sorted((item for item in review if isinstance(item, dict)
                   and all(isinstance(item.get(k), str) and item[k].strip() for k in ("name", "speaker"))
                   and all(type(item.get(k)) in (int, float) and math.isfinite(item[k])
                           for k in ("start", "end", "score"))
                   and 0 <= item["start"] < item["end"]), key=lambda item: item["start"])
# [SEMANTIC-END] DIARIZE:VOICE_SUGGESTIONS
