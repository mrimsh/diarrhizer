"""Optional call-wide regrouping of aligned words by enrolled voice."""

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import count

from diarrhizer.pipeline.voice_review import _selection
from diarrhizer.transcript import Transcript, change_speaker, speaker_id
from diarrhizer.voice_profiles import MIN_CLIP_SECONDS


# [SEMANTIC-BEGIN] VOICE:REGROUP
# @purpose: Split mixed labels and consolidate duplicate voices across a finished call
# @description: Use strict solo matches with three seconds of support across the call.
#   Protect manual edits and words without reliable timing. Apply selected changes against
#   the original row indices in one pass, independent of other candidates and label order.
# @inputs: current transcript, saved names, chronological comparison frames and recording channel
# @outputs: reviewable word ranges, updated segments and names for a manual revision
# @sideEffects: None. Profiles, diarization and the source transcript stay unchanged.
# @see: VOICE:TIMELINE, VOICE:WINDOW_REVIEW, TRANSCRIPT:REVISION
@dataclass(frozen=True)
class Correction:
    row: int
    speaker: str
    name: str
    start: float
    end: float
    text: str
    score: float


def _key(segment, name):
    return segment.get("channel"), segment.get("source_track"), name


def _targets(segments, names):
    targets = {}
    for s in segments:
        label = speaker_id(s)
        if names.get(label):
            targets.setdefault(_key(s, names[label]), label)
    return targets


def propose_regrouping(version: Transcript, names: dict, frames: list, channel: str) -> list[Correction]:
    if version.conflict:
        raise ValueError("Сначала выберите версию расшифровки.")
    support = Counter()
    for start, end, _, name in frames:
        if name:
            support[name] += end - start
    segments = version.segments
    targets = _targets(segments, names)
    ends = [f[1] for f in frames]
    proposals = []
    for row, segment in enumerate(segments):
        if (segment.get("channel", "") or "") != channel:
            continue
        if version.manual is not None and segment not in version.source:
            continue
        speaker = speaker_id(segment)
        hits = {}
        first = bisect_right(ends, segment.get("start", 0))
        for index in range(first, len(frames)):
            start, end, scores, name = frames[index]
            if start >= segment.get("end", 0):
                break
            if not name or support[name] < MIN_CLIP_SECONDS or targets.get(_key(segment, name)) == speaker:
                continue
            selection = _selection(segment, {"speaker": speaker, "start": start, "end": end})
            if selection:
                parts, selected = selection
                for word in parts[selected]["words"]:
                    hits[word["start"]] = (name, scores[name])
        if not hits:
            continue
        words = segment["words"]
        i = 0
        while i < len(words):
            hit = hits.get(words[i]["start"])
            if not hit:
                i += 1
                continue
            name, score = hit
            start = words[i]["start"]
            i += 1
            while i < len(words) and hits.get(words[i]["start"], (None,))[0] == name:
                score = min(score, hits[words[i]["start"]][1])
                i += 1
            end = words[i-1]["end"]
            parts, index = _selection(segment, {"speaker": speaker, "start": start, "end": end})
            proposals.append(Correction(row, speaker, name, start, end, parts[index]["text"], score))
    return proposals


def apply_regrouping(version: Transcript, names: dict, approved: list[Correction]) -> tuple[list, dict]:
    if version.conflict or not approved:
        raise ValueError("Выберите исправления для текущей версии.")
    segments = version.segments
    targets = _targets(segments, names)
    used = set(names) | {speaker_id(s) for s in version.source + segments}
    free = (f"Speaker_{i:02d}" for i in count(1) if f"Speaker_{i:02d}" not in used)
    by_row = defaultdict(list)
    for change in approved:
        by_row[change.row].append(change)
    result = []
    updated = dict(names)
    # Reuse an unnamed ID only if the user approved every word under it for one voice.
    grouped = defaultdict(list)
    for i, s in enumerate(segments):
        grouped[speaker_id(s)].append(i)
    for label, indices in grouped.items():
        if names.get(label) or not all(len(by_row[i]) == 1 for i in indices):
            continue
        key = _key(segments[indices[0]], by_row[indices[0]][0].name)
        if key not in targets and all(
            _key(segments[i], by_row[i][0].name) == key
            and by_row[i][0].text == segments[i]["text"] for i in indices
        ):
            targets[key] = label
            updated[label] = key[-1]
    for row, original in enumerate(segments):
        pieces = [original]
        for change in sorted(by_row[row], key=lambda c: c.start, reverse=True):
            hint = {"speaker": change.speaker, "start": change.start, "end": change.end}
            selection = _selection(pieces[0], hint)
            if not selection or selection[0][selection[1]]["text"] != change.text:
                raise ValueError("Границы реплики изменились. Повторите проверку.")
            parts, index = selection
            key = _key(original, change.name)
            if key not in targets:
                targets[key] = next(free)
                updated[targets[key]] = change.name
            pieces[:1] = parts
            pieces[index] = change_speaker(pieces[index], targets[key])
        result.extend(pieces)
    remaining = {speaker_id(s) for s in result}
    for change in approved:
        if change.speaker not in remaining:
            updated.pop(change.speaker, None)
    return sorted(result, key=lambda s: s["start"]), updated
# [SEMANTIC-END] VOICE:REGROUP
