"""Conservative voice checks for remaining unassigned solo intervals."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from diarrhizer.adapters.speaker_embedding import SpeakerEmbedding, VoiceExcerpt
from diarrhizer.voice_profiles import (
    MIN_CLIP_SECONDS,
    MIN_MARGIN,
    MIN_SIMILARITY,
    compare_voice,
    mean_voice,
)

if TYPE_CHECKING:
    from diarrhizer.pipeline.voice_refinement import _Voices, _Window

TRIMS_MS = ((20, 0), (0, 20), (20, 20), (40, 40))
LEAD = 0.12
PROFILE_FLOOR = MIN_SIMILARITY - MIN_MARGIN


# [SEMANTIC-BEGIN] DIARIZE:STABILITY
# @purpose: Recover an uncertain voice only when small inward boundary changes agree
# @description: Freeze strict examples in chronological order. Compare a fixed candidate to
#   the saved references and in-call means. For a pause, verify just one continuous run.
#   Repeat the entire decision on four trims. A failed repeat can only produce a review.
# @inputs: missed solo window, original strict evidence, references, audio and shared encoder
# @outputs: verification or manual review reason and exact bounds, or no candidate
# @sideEffects: Decodes an eligible window once and encodes only the necessary views
# @see: VOICE:EXCERPT, DIARIZE:CALL_VOICES, DIARIZE:VOICE_PROFILES
def _cosine(unit, sample):
    if not unit or len(unit) != len(sample):
        return -1.0
    return sum(a * b for a, b in zip(unit, sample))


def _similarity(unit, name, references):
    scores = {key: max(_cosine(unit, sample) for sample in samples) for key, samples in references.items()}
    score = scores.pop(name, -1.0)
    return score, score - max(scores.values(), default=-1.0)


class _Evidence:
    def __init__(self, vector, name, references, local, call):
        self.unit = mean_voice([vector]) if vector else []
        self.profile, self.profile_gap = _similarity(self.unit, name, references)
        self.local, self.local_gap = _similarity(self.unit, name, local.means)
        self.call, self.call_gap = _similarity(self.unit, name, call.means)

    def supports(self, profile, mean, *, margin=LEAD, require_local=True):
        return (self.profile >= profile and self.profile_gap >= margin
                and self.call >= mean and self.call_gap >= LEAD
                and (not require_local or (self.local >= mean and self.local_gap >= LEAD)))

    def votes(self, examples, count, floor=MIN_SIMILARITY):
        for example in examples:
            if _cosine(self.unit, example) >= floor:
                count -= 1
                if count == 0:
                    return True
        return False


@dataclass
class _Check:
    name: str
    references: dict
    local: "_Voices"
    call: "_Voices"

    def measure(self, vector):
        return _Evidence(vector, self.name, self.references, self.local, self.call)

    @cached_property
    def local_examples(self):
        return [mean_voice([w.embedding]) for w in self.local.groups.get(self.name, [])]

    @cached_property
    def call_examples(self):
        group = sorted(self.call.groups[self.name], key=lambda w: w.start)
        return [mean_voice([w.embedding]) for w in group]

    @cached_property
    def halves(self):
        middle = (len(self.call_examples) + 1) // 2
        return [mean_voice(group) for group in (self.call_examples[:middle], self.call_examples[middle:])]

    def automatic(self, clip, full, pause):
        if pause:
            if not full.supports(.40, .60):
                return None
            speech = clip.speech()
            if speech is None:
                return None
            clean = self.measure(speech.encode())
            if (clean.supports(PROFILE_FLOOR, MIN_SIMILARITY)
                    and clean.votes(self.local_examples, 3)
                    and self.measure(speech.central_second()).supports(PROFILE_FLOOR, MIN_SIMILARITY)):
                return "clean", speech
            return None

        if clip.duration < MIN_CLIP_SECONDS:
            if (full.supports(.50, MIN_SIMILARITY, require_local=self.name in self.local.means)
                    and full.votes(self.call_examples, 3) and full.votes(self.halves, 2)):
                return "call", clip
            if (full.supports(.50, MIN_SIMILARITY) and full.votes(self.local_examples, 2)
                    and self.measure(clip.encode(90)).supports(.50, .60)):
                return "local", clip

        if full.supports(.55, .60):
            middle = self.measure(clip.encode(90))
            if middle.supports(.55, .60):
                center = self.measure(clip.encode(80))
                if (center.supports(.55, .60)
                        and max(full.profile, middle.profile, center.profile) >= PROFILE_FLOOR):
                    return "stable", clip
        return None

    def suggest(self, clip, full):
        if not full.supports(.50, .55, margin=MIN_MARGIN) or not full.votes(self.local_examples, 3, .50):
            return False
        return ((full.profile >= .55 and min(full.profile_gap, full.local_gap, full.call_gap) >= .20)
                or self.measure(clip.encode(90)).supports(.50, .55))

    def survives_trims(self, clip: VoiceExcerpt, verified: VoiceExcerpt) -> bool:
        for left, right in TRIMS_MS:
            sample = clip.trim(left, right)
            repeat = sample and self.automatic(sample, self.measure(sample.encode()), clip.has_pause)
            if not repeat:
                return False
            if clip.has_pause:
                # The longest run can switch after a trim. Require the same speech.
                other = repeat[1]
                overlap = (min(verified.start + verified.duration, other.start + other.duration)
                           - max(verified.start, other.start))
                if overlap < 1.0:
                    return False
        return True


def verify_window(window: "_Window", references: dict, local: "_Voices", call: "_Voices",
                  encoder: SpeakerEmbedding, audio: Path) -> tuple[bool, dict] | None:
    name, _ = compare_voice(window.embedding, references, min_similarity=.40)
    if name not in call.means:
        return None
    check = _Check(name, references, local, call)
    full = check.measure(window.embedding)
    if not full.supports(.40, .55, margin=MIN_MARGIN, require_local=False):
        return None
    clip = encoder.excerpt(audio, window.start, window.end - window.start)
    if clip is None or clip.duration < 1:
        return None
    result = check.automatic(clip, full, clip.has_pause)
    start, end = window.start, window.end
    if result:
        reason, verified = result
        if not check.survives_trims(clip, verified):
            return False, {"name": name, "score": full.profile, "start": start, "end": end,
                           "reason": "boundary"}
        if clip.has_pause:
            start = max(start, verified.start)
            end = min(end, verified.start + verified.duration)
    elif check.suggest(clip, full):
        reason = "acoustic"
    else:
        return None
    return bool(result), {"name": name, "score": full.profile, "start": start, "end": end, "reason": reason}
# [SEMANTIC-END] DIARIZE:STABILITY
