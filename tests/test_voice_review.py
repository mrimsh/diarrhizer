import pytest

from diarrhizer.pipeline.voice_review import confirm_voice_review, pending_voice_reviews
from diarrhizer.transcript import Transcript


def _row(speaker="Speaker_01", channel="right"):
    return {"start": 0, "end": 3, "text": "Да, это так.", "speaker_id": speaker, "channel": channel,
            "words": [{"word": token, "start": i, "end": i + .9, "speaker_id": speaker, "channel": channel}
                      for i, token in enumerate(["Да,", "это", "так."])]}


HINT = {"start": 1, "end": 2, "speaker": "Speaker_01", "channel": "right", "score": .6, "name": "Анна"}


def test_review_changes_only_confirmed_words_and_never_uses_local_id():
    source = [_row("Speaker_00", "left"), _row()]
    current = Transcript(source, "base", None)
    review, = pending_voice_reviews(current, [HINT])
    assert review.text == "это"
    segments, names = confirm_voice_review(current, review, "Анна", {"Speaker_00": "Анна"})
    assert names == {"Speaker_00": "Анна", "Speaker_02": "Анна"}
    assert segments[0] == source[0]
    assert [s["speaker_id"] for s in segments[1:]] == ["Speaker_01", "Speaker_02", "Speaker_01"]
    assert [s["text"] for s in segments[1:]] == ["Да,", "это", "так."]
    assert segments[2]["words"] == [{**source[1]["words"][1], "speaker_id": "Speaker_02"}]
    assert source[1] == _row()
    edited = Transcript(source, "base", {"base_sha256": "base", "segments": segments})
    assert not pending_voice_reviews(edited, [HINT])
    other, = pending_voice_reviews(edited, [{**HINT, "start": 2, "end": 3}])
    assert other.text == "так."
    assert confirm_voice_review(edited, other, "Анна", names)[1] == names


@pytest.mark.parametrize("changes", [
    {"alignment_warning": "uncertain"}, {"words": []}, {"text": "Другой текст"},
    {"words": [{"start": None, "end": None}]}, {"speaker_id": "Speaker_02"},
    {"text": "Растянуто.", "words": [{"word": "Растянуто.", "start": 0., "end": 3.}]},
])
def test_review_does_not_assign_uncertain_phrase(changes):
    source = [{**_row(), **changes}]
    current = Transcript(source, "base", None)
    review, = pending_voice_reviews(current, [HINT])
    assert not review.text and review.row == 0
    with pytest.raises(ValueError):
        confirm_voice_review(current, review, "Анна", {})


def test_review_does_not_override_edits_or_conflicts():
    current = Transcript([_row()], "base", {"base_sha256": "base", "segments": [_row("Speaker_03")]})
    assert not pending_voice_reviews(current, [HINT])
    assert not pending_voice_reviews(Transcript([_row()], "new", current.manual), [HINT])
