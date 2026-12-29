"""Bind optional listening hints to the words of the open transcript."""

import math
from dataclasses import dataclass
from itertools import count

from diarrhizer.transcript import Transcript, change_speaker, speaker_id


# [SEMANTIC-BEGIN] VOICE:WINDOW_REVIEW
# @purpose: Offer a safe manual correction for one solo interval, independently of label naming
# @description: Only use unchanged, aligned words from the indicated speaker and audio channel.
#   Require the midpoint and at least half the word inside the checked interval.
#   Preserve text, timing and word metadata on both sides. Uncertain ranges are listen-only.
#   Never reapply a hint to words the user has already reassigned.
# @inputs: current transcript and validated, time-ordered review hints
# @outputs: candidate word ranges or a row for opening the manual editor
# @see: DIARIZE:VOICE_SUGGESTIONS, TRANSCRIPT:EDIT, GUI:VOICE_REVIEW
@dataclass(frozen=True)
class VoiceReview:
    hint: dict
    row: int | None
    parts: tuple[dict, ...] = ()
    selected: int = 0

    @property
    def text(self) -> str:
        return self.parts[self.selected]["text"] if self.parts else ""


def _selection(segment: dict, hint: dict) -> tuple[tuple[dict, ...], int] | None:
    words = segment.get("words")
    if (speaker_id(segment) != hint["speaker"] or segment.get("alignment_warning")
            or "start" not in segment or "end" not in segment or not isinstance(words, list)
            or not words or not segment.get("text", "").strip()):
        return None
    selected = []
    previous = segment["start"]
    for i, word in enumerate(words):
        if not isinstance(word, dict) or ("speaker_id" in word and speaker_id(word) != hint["speaker"]):
            return None
        start, end = word.get("start"), word.get("end")
        if (not all(type(t) in (int, float) and math.isfinite(t) for t in (start, end))
                or not previous <= start < end <= segment["end"]):
            return None
        overlap = min(end, hint["end"]) - max(start, hint["start"])
        if hint["start"] <= (start + end) / 2 < hint["end"] and overlap >= (end - start) / 2:
            selected.append(i)
        previous = end
    if not selected or selected[-1] - selected[0] + 1 != len(selected):
        return None
    first, stop = selected[0], selected[-1] + 1
    # Never reassign extra text that has no corresponding timed word.
    text = segment["text"]
    offsets = []
    cursor = 0
    for word in words:
        token = word.get("word")
        if not isinstance(token, str) or not token.strip():
            return None
        at = text.find(token.strip(), cursor)
        if at < 0 or text[cursor:at].strip():
            return None
        offsets.append(at)
        cursor = at + len(token.strip())
    if text[cursor:].strip():
        return None
    if first == 0 and stop == len(words):
        return (segment,), 0
    offsets.append(len(text))
    parts = []
    for a, b in ((0, first), (first, stop), (stop, len(words))):
        if a < b:
            parts.append({**segment, "words": words[a:b], "text": text[offsets[a]:offsets[b]].strip(),
                          "start": words[a]["start"] if a else segment["start"],
                          "end": words[b - 1]["end"] if b < len(words) else segment["end"]})
    return tuple(parts), int(first > 0)


def _locate(segments: list[dict], hint: dict) -> VoiceReview:
    overlapping = [(i, s) for i, s in enumerate(segments)
                   if s.get("end", 0) > hint["start"] and s.get("start", 0) < hint["end"]
                   and ("channel" not in hint or s.get("channel") == hint["channel"])]
    aligned = [VoiceReview(hint, i, *selection) for i, s in overlapping if (selection := _selection(s, hint))]
    if len(aligned) == 1:
        return aligned[0]
    row = max(overlapping, default=(None, None),
              key=lambda pair: min(pair[1]["end"], hint["end"]) - max(pair[1]["start"], hint["start"]))[0]
    return VoiceReview(hint, row)


def pending_voice_reviews(transcript: Transcript, hints: list[dict]) -> list[VoiceReview]:
    if transcript.conflict:
        return []
    reviews = []
    for hint in hints:
        review = _locate(transcript.segments, hint)
        if transcript.manual is not None:
            original = _locate(transcript.source, hint)
            if original.parts and (not review.parts or
                                   original.parts[original.selected]["words"] != review.parts[review.selected]["words"]):
                continue
            if not original.parts:
                if review.row is not None and transcript.segments[review.row] not in transcript.source:
                    continue
                review = VoiceReview(hint, review.row)
        reviews.append(review)
    return reviews
# [SEMANTIC-END] VOICE:WINDOW_REVIEW


# [SEMANTIC-BEGIN] VOICE:VERIFIED
# @purpose: Limit automatic boundary corrections to the same aligned words available for review
# @description: Work on the baseline transcript after ordinary phrase and jitter handling.
#   If words cannot be isolated safely, keep their speaker and queue the audio for listening.
# @inputs: merged baseline, checked ranges with target IDs and the pending review list
# @outputs: corrected transcript and applied ranges
# @sideEffects: Appends unaligned ranges to review, never modifies source words
# @see: VOICE:WINDOW_REVIEW, MERGE:VOICE_PROPOSALS, DIARIZE:GUARD
def apply_verified_voices(segments: list[dict], verified: list[dict], review: list[dict]) -> tuple[list, list]:
    result = list(segments)
    applied = []
    for item in verified:
        selection = _locate(result, item)
        if not selection.parts:
            review.append({**item, "reason": "alignment"})
            continue
        parts = list(selection.parts)
        chosen = parts[selection.selected]
        parts[selection.selected] = change_speaker(chosen, item["target"])
        result[selection.row:selection.row + 1] = parts
        applied.append(item)
    if applied:
        result.sort(key=lambda s: s["start"])
    return result, applied
# [SEMANTIC-END] VOICE:VERIFIED


# [SEMANTIC-BEGIN] VOICE:REVIEW
# @purpose: Apply one explicitly confirmed voice without renaming the original speaker label
# @description: Reuse an already named speaker on the same channel or reserve a fresh ID.
#   Leave all unrelated words and the original transcript untouched.
# @inputs: open transcript, selected review, confirmed display name and saved job names
# @outputs: new segment list and speaker mapping for the existing manual revision workflow
# @errors: ValueError for unaligned, stale or empty confirmations
# @see: VOICE:WINDOW_REVIEW, TRANSCRIPT:REVISION
def confirm_voice_review(transcript: Transcript, review: VoiceReview, name: str, names: dict) -> tuple[list, dict]:
    name = name.strip()
    if not name or not review.parts or review not in pending_voice_reviews(transcript, [review.hint]):
        raise ValueError("Нужны имя и реплика с точной привязкой слов.")
    parts = list(review.parts)
    chosen = parts[review.selected]
    segments = list(transcript.segments)
    target = next((speaker_id(s) for s in segments if names.get(speaker_id(s)) == name
                   and s.get("channel") == chosen.get("channel")
                   and s.get("source_track") == chosen.get("source_track")), None)
    if target is None:
        used = set(names) | {speaker_id(s) for s in transcript.source + segments}
        ids = (f"Speaker_{i:02d}" for i in count(1))
        target = next(label for label in ids if label not in used)
    if target == speaker_id(chosen):
        raise ValueError("Эта реплика уже подписана выбранным именем.")
    parts[review.selected] = change_speaker(chosen, target)
    segments[review.row:review.row + 1] = parts
    if len(parts) > 1:
        segments.sort(key=lambda s: s.get("start", 0))
    return segments, {**names, target: name}
# [SEMANTIC-END] VOICE:REVIEW
