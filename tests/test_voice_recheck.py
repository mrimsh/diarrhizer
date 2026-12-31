from copy import deepcopy

import pytest

from diarrhizer.pipeline.voice_recheck import apply_regrouping, propose_regrouping
from diarrhizer.transcript import Transcript, speaker_id


def turn(label, start, text, **kwargs):
    words = [{"word": word, "speaker_id": label, "start": start+i, "end": start+i+1}
             for i, word in enumerate(text.split())]
    return {"start": start, "end": start+len(words), "text": text, "speaker_id": label, "words": words, **kwargs}


def hit(start, end, name):
    return start, end, {name: .8}, name


def test_split_mixed_and_join_duplicate_labels_without_cascading():
    rows = [turn("Speaker_01", 0, "one two three"), turn("Speaker_02", 3, "four five six"),
            turn("Speaker_03", 6, "a a unknown b b a"), turn("Speaker_04", 12, "more b")]
    version = Transcript(deepcopy(rows), "hash", None)
    frames = [hit(0, 3, "A"), hit(3, 6, "B"), hit(6, 8, "A"), hit(8, 9, None),
              hit(9, 11, "B"), hit(11, 12, "A"), hit(12, 14, "B")]
    names = {"Speaker_01": "A", "Speaker_02": "B"}
    changes = propose_regrouping(version, names, frames, "")
    assert [c.text for c in changes] == ["a a", "b b", "a", "more b"]
    result, updated = apply_regrouping(version, names, changes)
    assert names == updated
    assert [speaker_id(s) for s in result] == [f"Speaker_{i:02d}" for i in [1, 2, 1, 3, 2, 1, 2]]
    assert all(w["speaker_id"] == speaker_id(s) for s in result for w in s["words"])
    assert version.source == rows
    assert [(w["word"], w["start"], w["end"]) for s in result for w in s["words"]] == [
        (w["word"], w["start"], w["end"]) for s in rows for w in s["words"]]
    result, _ = apply_regrouping(version, names, changes[1:2])
    assert [s["text"] for s in result[2:]] == ["a a unknown", "b b", "a", "more b"]


def test_unaligned_edited_and_insufficient_evidence_are_left_alone():
    rows = [turn("Speaker_01", i, "a b c") for i in range(0, 12, 3)]
    rows[0]["words"][2]["end"] = None
    rows[1]["alignment_warning"] = "uncertain"
    manual = deepcopy(rows)
    manual[2] = turn("Speaker_02", 6, "a b c")
    version = Transcript(rows, "hash", {"base_sha256": "hash", "segments": manual})
    assert not propose_regrouping(version, {}, [hit(0, 9, "A"), hit(9, 11, "B")], "")
    with pytest.raises(ValueError):
        apply_regrouping(version, {}, [])


def test_reuse_identity_only_on_same_source_and_merge_repeated_name():
    rows = [turn("Speaker_00", 0, "me", channel="left", source_track=1),
            turn("Speaker_01", 0, "a a", channel="right", source_track=2),
            turn("Speaker_02", 2, "a a", channel="right", source_track=2)]
    version = Transcript(rows, "hash", None)
    frames = [hit(0, 2, "A"), hit(2, 4, "A")]
    for names in ({"Speaker_00": "A"}, {"Speaker_01": "A", "Speaker_02": "A"}):
        changes = propose_regrouping(version, names, frames, "right")
        result, updated = apply_regrouping(version, names, changes)
        assert result[0] == rows[0]
        assert speaker_id(result[1]) == speaker_id(result[2]) != "Speaker_00"
        assert updated[speaker_id(result[1])] == "A"
        if "Speaker_00" in names:
            assert speaker_id(result[1]) == "Speaker_01"


def test_recheck_cuts_mixed_turn_at_phrases_and_keeps_solo_boundaries():
    from diarrhizer.voice_recording import _recheck_windows

    windows = list(_recheck_windows([(0, 5), (6, 11), (12, 12.5)], [.5, 2, 2.2, 5.5]))
    assert windows == [(0, 2), (2, 5), (6, 8.5), (8.5, 11)]


def test_partial_selection_does_not_name_unchecked_words():
    rows = [turn("Speaker_01", 0, "hello again"), turn("Speaker_01", 2, "left unchanged")]
    version = Transcript(rows, "hash", None)
    changes = propose_regrouping(version, {}, [hit(0, 4, "A")], "")
    result, names = apply_regrouping(version, {}, changes[:1])
    assert names == {"Speaker_02": "A"}
    assert result[1] == rows[1]


def test_result_recheck_preview_cancel_apply_and_stale(qapp, tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtWidgets import QDialog, QMessageBox

    from diarrhizer.transcript import MANUAL, SOURCE, load_transcript
    from diarrhizer.utils import write_json_atomic
    from diarrhizer.voice_profiles import DIARIZATION, save_voice_sample
    from diarrhizer_gui.screens import result_screen, voice_recheck_dialog

    job = tmp_path / "job"
    rows = [turn("Speaker_01", 0, "a b c"), turn("Speaker_02", 3, "d e f")]
    write_json_atomic(job / SOURCE, {"segments": rows})
    write_json_atomic(job / "meta/run.json", {"input_path": str(tmp_path / "call.wav")})
    write_json_atomic(job / DIARIZATION, {"segments": rows})
    write_json_atomic(job / "speakers.json", {"Speaker_01": "Ann", "Speaker_02": "Bob"})
    (job / "audio").mkdir()
    (job / "audio/normalized.wav").touch()
    save_voice_sample(tmp_path, job, "Speaker_01", "Ann", [1, 0])
    original = (job / SOURCE).read_bytes()
    screen = result_screen.ResultScreen()
    monkeypatch.setattr(screen, "_load_audio", lambda: None)
    assert screen.load(job)
    assert screen._recheck_button.isEnabled()
    errors = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: errors.append(a[-1]))

    class Worker(QObject):
        message = Signal(object)
        exited = Signal(int)

        def __init__(self, task, args, parent):
            super().__init__(parent)

        def start(self):
            self.message.emit(("finished", [hit(0, 6, "Ann")]))
            self.exited.emit(0)

    def inspect(dialog):
        assert len(dialog.changes) == 1
        assert not dialog.approved()
        dialog.choose.click()
        assert dialog.approved()[0].text == "d e f"
        if action == "stale":
            save_voice_sample(tmp_path, job, "Speaker_01", "Ann", [0, 1])
        return QDialog.DialogCode.Rejected if action == "cancel" else QDialog.DialogCode.Accepted

    monkeypatch.setattr(voice_recheck_dialog, "ChildProcess", Worker)
    monkeypatch.setattr(voice_recheck_dialog.VoiceRecheckDialog, "exec", inspect)
    for action in ("cancel", "stale", "save"):
        screen._recheck_speakers()
        if action != "save":
            assert not (job / MANUAL).exists()
    assert len(errors) == 1 and "изменились" in errors[0]
    assert (job / SOURCE).read_bytes() == original
    assert {speaker_id(s) for s in load_transcript(job).segments} == {"Speaker_01"}
    assert "Ann" in (job / "export/result.txt").read_text(encoding="utf-8")
