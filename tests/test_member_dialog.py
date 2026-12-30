import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QObject, QPoint, Qt, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QInputDialog

from diarrhizer.members import edit_member, roster
from diarrhizer.projects import ensure_scope, scope_file
from diarrhizer.voice_profiles import read_voice_profiles, save_voice_sample
from diarrhizer.voice_recording import Recording
from diarrhizer_gui.screens import voice_recording_panel
from diarrhizer_gui.screens.member_dialog import MemberDialog
from diarrhizer_gui.screens.voice_timeline import VoiceTimeline


def test_profile_list_and_multi_transfer(qapp, tmp_path, monkeypatch):
    team = ensure_scope(tmp_path, "Project", "Team")
    other = ensure_scope(tmp_path, "Target")
    save_voice_sample(team, team / "call", "Speaker_00", "Anna", [1, 0])
    edit_member(team, "Bill")
    before = scope_file(team).read_bytes()
    d = MemberDialog(None, team)
    assert d.scope == team and d.selected() == ["Anna"]
    assert d.samples.count() == 1 and not d.inspect.isEnabled() and d.discard.isEnabled()
    assert scope_file(team).read_bytes() == before
    d.people.selectAll()
    assert not d.remove.isEnabled() and d.move.isEnabled()
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args: ("Проект · Target", True))
    d.copy.click()
    assert roster(other) == roster(team) and d.changed
    d.search.setText("ann")
    assert d.selected() == ["Anna"]
    monkeypatch.setattr(d, "_confirm", lambda message: True)
    d.discard.click()
    assert roster(team) == (["Anna", "Bill"], {})
    assert "Anna" in read_voice_profiles(other)
    d.reject()


def test_drag_zoom_seek_and_listen(qapp):
    view = VoiceTimeline()
    view.resize(800, 175)
    view.reset(100)
    view.show_scores(["A", "B"], [(10, 18, {"A": .91, "B": .3}, "A")])
    view.show()
    qapp.processEvents()
    events = []
    view.selected.connect(lambda a, b: events.append((a, b)))
    view.listen.connect(lambda a, b: events.append(("play", a, b)))
    left = Qt.MouseButton.LeftButton
    QTest.mousePress(view, left, pos=QPoint(round(view.x(26)), 60))
    QTest.mouseRelease(view, left, pos=QPoint(round(view.x(11)), 60))
    assert events[-1] == pytest.approx((11, 26), abs=.1)
    view.zoom(.25, 15)
    assert view.span == 25 and view.at(view.x(13)) == pytest.approx(13)
    QTest.mouseDClick(view, left, pos=QPoint(round(view.x(14)), 60))
    assert events[-1] == ("play", 10, 18)
    view.close()


class Worker(QObject):
    message = Signal(object)
    exited = Signal(int)

    def __init__(self, task, args, owner):
        super().__init__(owner)
        self.args = args
        self.killed = False

    def start(self):
        pass

    def kill(self):
        self.killed = True

    def finish(self, result):
        self.message.emit(("finished", result))
        self.exited.emit(0)


def test_manual_interval_comparison_and_stale_result(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(voice_recording_panel, "ChildProcess", Worker)
    scope = ensure_scope(tmp_path, "P")
    file = tmp_path / "clip.wav"
    file.touch()
    d = MemberDialog(None, scope)
    d.tabs.setCurrentIndex(1)
    p = d.audio
    p.source = Recording(file, track=2)
    p.timeline.reset(35)
    p.person.setEditText("New")
    p.select(1, 2.9)
    assert not p.enroll.isEnabled()
    p.select(3, 9)
    p.enroll.click()
    assert p.worker.args == (p.source, (3, 9), None)
    p.worker.finish(([2, 0], [(3.1, 8.8)]))
    assert d.selected() == ["New"] and d.inspect.isEnabled()
    assert d.changed and d.samples.count() == 1
    opened = []
    monkeypatch.setattr(p, "open_sources", lambda sources, **kwargs: opened.append((sources[0].path, kwargs)))
    d.inspect.click()
    assert opened == [(file, {"channel": "", "track": 2, "excerpt": (3.1, 8.8)})]
    saved = scope_file(scope).read_bytes()
    p.compare.click()
    p.worker.finish([(3, 8, {"New": .87}, "New")])
    assert p.timeline.names == ["New"] and p.timeline.frames[0][-1] == "New"
    assert scope_file(scope).read_bytes() == saved
    p.person.setEditText("Other")
    p.enroll.click()
    file.write_bytes(b"changed")
    p.worker.finish(([0, 2], [(3, 9)]))
    assert scope_file(scope).read_bytes() == saved
    assert "изменил" in p.note.text()
    p.enroll.click()
    old = p.worker
    d.reject()
    assert old.killed
    old.finish(([0, 2], [(3, 9)]))
    assert scope_file(scope).read_bytes() == saved


def test_filter_does_not_recompute_a_winner_or_merge_scopes(qapp, tmp_path):
    scope = ensure_scope(tmp_path, "P", "T")
    for directory, name, vector in ((scope, "A", [1, 0]), (scope.parent, "B", [0, 1])):
        save_voice_sample(directory, directory / "job", "Speaker_00", name, vector)
    d = MemberDialog(None, scope)
    p = d.audio
    assert set(p._references()) == {"A"}
    p.project.setChecked(True)
    assert set(p._references()) == {"A", "B"}
    p._names = ["A", "B"]
    p._frames = [(2, 6, {"A": .75, "B": .72}, None)]
    p.only.setChecked(True)
    assert p.timeline.names == ["A"] and p.timeline.frames[0][-1] is None
    assert roster(scope)[0] == ["A"]
    d.reject()


def test_copied_voice_is_one_competitor_but_different_voices_stay_separate(qapp, tmp_path):
    team = ensure_scope(tmp_path, "P", "T")
    for member, vector in (("A", [1, 0]), ("B", [0, 1]), ("B (проект)", [-1, 0])):
        save_voice_sample(team, team / "job", "Speaker_00", member, vector)
    for member in ("A", "B"):
        save_voice_sample(team.parent, team / "job", "Speaker_00", member, [1, 0])
    d = MemberDialog(None, team)
    d.audio.project.setChecked(True)
    assert d.audio._references() == {"A": [[1, 0]], "B": [[0, 1]],
                                     "B (проект)": [[-1, 0]], "B (проект 2)": [[1, 0]]}
    d.reject()


def test_copied_profile_plays_source_call_from_another_team(qapp, tmp_path, monkeypatch):
    from diarrhizer.members import transfer_members
    from diarrhizer.utils import write_json_atomic

    team = ensure_scope(tmp_path, "P", "T")
    dest = ensure_scope(tmp_path, "Q")
    job = team / "call"
    (job / "audio").mkdir(parents=True)
    for suffix in ("left", "right"):
        (job / f"audio/normalized_{suffix}.wav").touch()
    write_json_atomic(job / "meta/run.json", {"pipeline_config": {"channel_mode": "me-others", "my_channel": "left"}})
    save_voice_sample(team, job, "Speaker_01", "A", [1, 0], details={"channel": "right", "ranges": [[12, 16]]})
    transfer_members(tmp_path, team, dest, ["A"], move=True)
    d = MemberDialog(None, dest)
    opened = []
    monkeypatch.setattr(d.audio, "open_sources", lambda sources, **kw: opened.append((sources, kw)))
    d.inspect.click()
    sources, opts = opened[0]
    assert opts == {"channel": "right", "track": 1, "excerpt": (12, 16)}
    assert next(s for s in sources if s.channel == opts["channel"]).path == job / "audio/normalized_right.wav"
    d.reject()


def test_open_specific_profile_from_result_keeps_draft(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMenu

    from diarrhizer.utils import write_json_atomic
    from diarrhizer_gui.screens import member_dialog, result_screen

    team = ensure_scope(tmp_path, "P", "Team")
    job = team / "job"
    write_json_atomic(job / "merged/segments.json", {
        "segments": [{"start": 0, "end": 4, "speaker": "Speaker_00", "text": "Hello"}],
    })
    edit_member(team, "A")
    save_voice_sample(team, job, "Speaker_00", "B", [0, 1])
    screen = result_screen.ResultScreen()
    assert screen.load(job)
    field = screen._speaker_fields["Speaker_00"]
    field.setText("B")
    opened = []

    def inspect(*args, **kwargs):
        dialog = MemberDialog(*args, **kwargs)
        opened.append((dialog.selected(), dialog.tabs.currentIndex(), dialog.samples.count()))
        dialog.reject()
        return True

    monkeypatch.setattr(member_dialog, "open_members", inspect)
    menu = QMenu()
    screen._roster_menu(menu, field)
    next(a for a in menu.actions() if a.text() == "Открыть профиль участника…").trigger()
    screen._members_button.click()
    assert opened == [(["B"], 0, 1), ([], 1, 0)]
    assert field.text() == "B" and not (job / "speakers.json").exists()
