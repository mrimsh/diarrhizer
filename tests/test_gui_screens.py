"""Offscreen tests of the GUI screens and their pure helpers.

Every screen's QSettings is redirected to a temp INI file (ini_settings),
so nothing here touches the real settings store.
"""

import gc
import json
from pathlib import Path

import pytest

pytest.importorskip("PySide6", reason="GUI extra not installed")

from PySide6.QtCore import QCoreApplication, QEvent, QMimeData, QModelIndex, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDragEnterEvent, QDropEvent  # noqa: E402
from PySide6.QtWidgets import QDialog, QMessageBox, QPushButton  # noqa: E402

from diarrhizer.audio_formats import ENV_AUDIO_FORMATS_FILE  # noqa: E402
from diarrhizer_gui import settings_keys  # noqa: E402
from diarrhizer_gui.job_queue import (  # noqa: E402
    CANCELLED,
    DONE,
    PENDING,
    RUNNING,
    JobQueue,
    QueuedRun,
)
from diarrhizer_gui.screens import history_screen, new_job_screen, result_screen  # noqa: E402


@pytest.fixture
def isolated(ini_settings, tmp_path, monkeypatch):
    _path, factory = ini_settings
    monkeypatch.setattr(new_job_screen, "QSettings", factory)
    monkeypatch.setattr(history_screen, "QSettings", factory)
    monkeypatch.setenv(ENV_AUDIO_FORMATS_FILE, str(tmp_path / "audio_formats.json"))
    return factory


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


# --- job queue ---------------------------------------------------------------


def _run(label, **kwargs):
    return QueuedRun(mode="full", kwargs=kwargs, label=label)


def test_queue_runs_in_order_and_starts_a_new_batch_when_idle():
    queue = JobQueue()
    queue.add([_run("a"), _run("b")])
    first = queue.next_pending()
    first.status = RUNNING
    assert queue.current() is first
    assert queue.position(first) == (1, 2)
    first.status = DONE
    queue.add([_run("c")])  # still active (b pending): appended to the batch
    assert [i.label for i in queue.items] == ["a", "b", "c"]
    for item in queue.items:
        item.status = DONE
    queue.add([_run("d")])  # idle: a fresh batch
    assert [i.label for i in queue.items] == ["d"]


def test_cancel_pending_leaves_the_running_item_alone():
    queue = JobQueue()
    queue.add([_run("a"), _run("b"), _run("c")])
    queue.items[0].status = RUNNING
    assert queue.cancel_pending() == 2
    assert [i.status for i in queue.items] == [RUNNING, CANCELLED, CANCELLED]
    assert queue.counts()[CANCELLED] == 2


def test_busy_job_dirs_cover_pending_and_running_jobs(tmp_path):
    queue = JobQueue()
    queue.add([_run("a", job_dir=tmp_path / "a"), _run("b", job_dir=tmp_path / "b"), _run("c")])
    queue.items[0].status = DONE
    assert queue.busy_job_dirs() == {(tmp_path / "b").resolve()}
    assert queue.items[2].status == PENDING


# --- New Job ---------------------------------------------------------------------


def test_new_job_makes_one_run_per_file_and_remembers_the_parameters(qapp, isolated, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    folder = tmp_path / "calls"
    _touch(folder / "a.m4a")
    _touch(folder / "b.amr")
    _touch(folder / "notes.txt")

    screen = new_job_screen.NewJobScreen()
    assert screen.add_paths([folder]) == 2
    assert screen.add_paths([folder]) == 0  # no duplicates
    screen._language_combo.setCurrentText("ru")
    screen._min_speakers.setValue(2)
    screen._max_speakers.setValue(2)
    screen._prompt_edit.setPlainText("ООО Ромашка")
    received = []
    screen.runs_requested.connect(received.append)

    assert screen._run_button.isEnabled()
    assert screen._run_button.text() == "Запустить (2 файла)"
    screen._run_button.click()

    (runs,) = received
    assert [Path(r.kwargs["input_path"]).name for r in runs] == ["a.m4a", "b.amr"]
    for run in runs:
        assert run.mode == "full"
        assert run.kwargs["language"] == "ru"
        assert (run.kwargs["min_speakers"], run.kwargs["max_speakers"]) == (2, 2)
        assert run.kwargs["asr_initial_prompt"] == "ООО Ромашка"
        assert "job_dir" not in run.kwargs  # MainWindow assigns it when the run starts
    assert screen._files.count() == 0

    again = new_job_screen.NewJobScreen()
    assert again._language_combo.currentText() == "ru"
    assert (again._min_speakers.value(), again._max_speakers.value()) == (2, 2)
    assert again._prompt_edit.toPlainText() == "ООО Ромашка"


def test_full_mode_needs_an_hf_token(qapp, isolated, tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    screen = new_job_screen.NewJobScreen()
    screen.add_paths([_touch(tmp_path / "call.wav")])
    screen._mode_combo.setCurrentIndex(screen._mode_combo.findData("full"))
    assert not screen._run_button.isEnabled()
    assert "HF-токен" in screen._warning_label.text()

    screen._mode_combo.setCurrentIndex(screen._mode_combo.findData("asr_only"))
    assert screen._run_button.isEnabled()


def test_asr_profile_glossary_and_real_vad_reach_queue_and_survive_reopening(qapp, isolated, tmp_path):
    screen = new_job_screen.NewJobScreen()
    screen._mode_combo.setCurrentIndex(screen._mode_combo.findData("asr_only"))
    screen.add_paths([_touch(tmp_path / "call.wav")])
    screen._asr_profile_combo.setCurrentIndex(screen._asr_profile_combo.findData("ru-call"))
    screen._glossary_edit.setPlainText("Анна\n.NET")
    screen._prompt_edit.setPlainText("Рабочая встреча.")
    screen._vad_onset_spin.setValue(.45)
    screen._vad_offset_spin.setValue(.25)
    screen._chunk_size_spin.setValue(18)
    queued = []
    screen.runs_requested.connect(queued.extend)
    screen._emit_run_requested()
    assert len(queued) == 1
    kwargs = queued[0].kwargs
    assert kwargs["asr_profile"] == "ru-call" and kwargs["asr_glossary"] == "Анна\n.NET"
    assert kwargs["asr_initial_prompt"] == "Рабочая встреча."
    assert (kwargs["asr_vad_onset"], kwargs["asr_vad_offset"], kwargs["asr_chunk_size"]) == (.45, .25, 18)
    again = new_job_screen.NewJobScreen()
    assert again._asr_profile_combo.currentData() == "ru-call"
    assert again._glossary_edit.toPlainText() == "Анна\n.NET"
    assert (again._vad_onset_spin.value(), again._vad_offset_spin.value(), again._chunk_size_spin.value()) == (.45, .25, 18)
    again._reset_advanced()
    assert again._asr_profile_combo.currentData() == "default"
    assert again._glossary_edit.toPlainText() == "Анна\n.NET"
    assert again._prompt_edit.toPlainText() == "Рабочая встреча."


def test_invalid_vad_hysteresis_prevents_queueing(qapp, isolated, tmp_path):
    screen = new_job_screen.NewJobScreen()
    screen._mode_combo.setCurrentIndex(screen._mode_combo.findData("asr_only"))
    screen.add_paths([_touch(tmp_path / "call.wav")])
    queued = []
    screen.runs_requested.connect(queued.extend)
    screen._vad_onset_spin.setValue(.2)
    screen._vad_offset_spin.setValue(.3)
    assert not screen._run_button.isEnabled()
    assert "VAD" in screen._warning_label.text()
    screen._emit_run_requested()
    assert not queued
    screen._vad_offset_spin.setValue(.1)
    assert screen._run_button.isEnabled()


def test_busy_screen_queues_instead_of_starting(qapp, isolated, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    screen = new_job_screen.NewJobScreen()
    screen.add_paths([_touch(tmp_path / "call.wav")])
    screen.set_busy(True)
    assert screen._run_button.text() == "Добавить в очередь"


def _file_screen(tmp_path, names):
    screen = new_job_screen.NewJobScreen()
    for name in names:
        screen.add_paths([_touch(tmp_path / name)])
    return screen


def _names(screen):
    return [Path(p).name for p in screen._selected_files()]


def test_new_job_file_order_follows_the_list_and_reaches_the_runs(qapp, isolated, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    screen = _file_screen(tmp_path, ["a.wav", "b.wav", "c.wav"])
    screen._files.model().moveRow(QModelIndex(), 2, QModelIndex(), 0)  # what a drag-and-drop move does
    assert _names(screen) == ["c.wav", "a.wav", "b.wav"]
    # the path travels with the row, and the visible text still matches it
    for i in range(screen._files.count()):
        entry = screen._files.item(i)
        assert entry.data(Qt.ItemDataRole.UserRole) == str(tmp_path / entry.text().split()[0])
    assert screen._run_button.isEnabled()
    received = []
    screen.runs_requested.connect(received.append)
    screen._run_button.click()
    (runs,) = received
    assert [r.label for r in runs] == ["c.wav", "a.wav", "b.wav"]


def test_new_job_up_down_buttons_move_the_selection(qapp, isolated, tmp_path):
    screen = _file_screen(tmp_path, ["a.wav", "b.wav", "c.wav", "d.wav"])
    files = screen._files
    files.item(2).setSelected(True)
    files.item(3).setSelected(True)
    screen._move_selected(-1)
    assert _names(screen) == ["a.wav", "c.wav", "d.wav", "b.wav"]
    assert [e.text().split()[0] for e in files.selectedItems()] == ["c.wav", "d.wav"]
    screen._move_selected(-1)
    screen._move_selected(-1)  # already at the top: stays
    assert _names(screen) == ["c.wav", "d.wav", "a.wav", "b.wav"]
    screen._move_selected(1)
    assert _names(screen) == ["a.wav", "c.wav", "d.wav", "b.wav"]
    screen._move_selected(1)
    screen._move_selected(1)  # at the bottom: stays
    assert _names(screen) == ["a.wav", "b.wav", "c.wav", "d.wav"]
    assert screen._files.count() == 4


def test_new_job_sort_by_name_keeps_paths_and_selection(qapp, isolated, tmp_path):
    screen = _file_screen(tmp_path, ["b.wav", "C.wav", "a.wav"])
    screen._files.item(0).setSelected(True)  # b.wav
    screen._sort_by_name()
    assert _names(screen) == ["a.wav", "b.wav", "C.wav"]
    assert [Path(e.data(Qt.ItemDataRole.UserRole)).name for e in screen._files.selectedItems()] == ["b.wav"]
    assert screen._files.count() == 3


def test_new_job_list_still_takes_files_dropped_from_outside(qapp, isolated, tmp_path):
    screen = _file_screen(tmp_path, ["a.wav"])
    outside = _touch(tmp_path / "other" / "z.wav")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(outside))])
    enter = QDragEnterEvent(QPointF(5, 5).toPoint(), Qt.DropAction.CopyAction, mime,
                            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    screen._files.dragEnterEvent(enter)
    assert enter.isAccepted()
    drop = QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, mime,
                      Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    screen._files.dropEvent(drop)
    assert _names(screen) == ["a.wav", "z.wav"]


def test_plural():
    assert [new_job_screen.plural(n, "файл", "файла", "файлов") for n in (1, 2, 5, 11, 21, 22, 25)] == [
        "файл", "файла", "файлов", "файлов", "файл", "файла", "файлов"
    ]


# --- History ---------------------------------------------------------------------------


def _unfinished_job(out: Path) -> Path:
    job_dir = out / "call_20260102_030405"
    _write(job_dir / "meta" / "run.json", {
        "input_path": "D:/calls/call.m4a",
        "pipeline_config": {"language": "ru", "min_speakers": 2, "max_speakers": 2},
    })
    _touch(job_dir / "audio" / "normalized.wav")
    _write(job_dir / "asr" / "transcript.json", {"segments": []})
    return job_dir


def test_history_resume_emits_a_run_from_the_first_missing_stage(qapp, isolated, tmp_path):
    out = tmp_path / "out"
    job_dir = _unfinished_job(out)
    isolated().setValue(settings_keys.OUT_DIR, str(out))

    screen = history_screen.HistoryScreen()
    (job,) = screen._jobs
    assert job.resumable
    received = []
    screen.runs_requested.connect(received.append)
    screen._resume(job)

    (runs,) = received
    assert runs[0].kwargs["from_stage"] == "diarize"
    assert runs[0].job_dir == job_dir
    assert "диаризация" in runs[0].label


def test_history_disables_delete_and_resume_for_a_running_job(qapp, isolated, tmp_path):
    out = tmp_path / "out"
    job_dir = _unfinished_job(out)
    isolated().setValue(settings_keys.OUT_DIR, str(out))

    screen = history_screen.HistoryScreen(is_busy=lambda d: d == job_dir)
    actions = screen._table.cellWidget(0, 6)
    buttons = {b.text(): b for b in actions.findChildren(QPushButton)}
    assert not buttons["Удалить"].isEnabled()
    assert not buttons["Продолжить"].isEnabled()


def _complete_job(out: Path) -> Path:
    job_dir = _unfinished_job(out)
    _touch(job_dir / "diar" / "diarization.json")
    _touch(job_dir / "merged" / "segments.json")
    _touch(job_dir / "export" / "result.md")
    return job_dir


def _record_source(job_dir: Path, source: Path) -> None:
    """Make the job's recorded source file `source` (the helpers above name a path that does not exist)."""
    meta = json.loads((job_dir / "meta" / "run.json").read_text(encoding="utf-8"))
    meta["input_path"] = str(source)
    _write(job_dir / "meta" / "run.json", meta)


def _restart_button(screen) -> QPushButton:
    actions = screen._table.cellWidget(0, 6)
    return next(b for b in actions.findChildren(QPushButton) if b.text() == "Перезапустить этап")


def _answer(monkeypatch, answer=QDialog.DialogCode.Accepted, edit=None):
    """Stand in for the restart dialog's event loop: `edit(dialog)` plays the
    user changing settings, `answer` is how it is closed. The dialogs it was
    asked to show are returned."""
    shown = []

    def exec_(dialog):
        shown.append(dialog)
        if edit is not None:
            edit(dialog)
        return answer

    monkeypatch.setattr(history_screen.RestartDialog, "exec", exec_)
    return shown


def _warnings(monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, text, *_args: shown.append(text))
    return shown


def test_history_restart_menu_greys_out_stages_without_inputs(qapp, isolated, tmp_path):
    out = tmp_path / "out"
    _unfinished_job(out)  # converted and transcribed, nothing after that
    isolated().setValue(settings_keys.OUT_DIR, str(out))

    screen = history_screen.HistoryScreen()
    button = _restart_button(screen)

    enabled = {action.text(): action.isEnabled() for action in button.menu().actions()}
    assert enabled == {
        "Конвертация": True,
        "Распознавание": True,
        "Диаризация": True,
        "Объединение": False,
        "Экспорт": False,
    }
    assert button.isEnabled()


def test_history_disables_restart_for_a_running_job(qapp, isolated, tmp_path):
    out = tmp_path / "out"
    job_dir = _complete_job(out)
    isolated().setValue(settings_keys.OUT_DIR, str(out))

    assert not _restart_button(history_screen.HistoryScreen(is_busy=lambda d: d == job_dir)).isEnabled()
    assert _restart_button(history_screen.HistoryScreen()).isEnabled()


def test_history_restart_emits_a_forced_run_of_the_stage(qapp, isolated, tmp_path, monkeypatch):
    out = tmp_path / "out"
    job_dir = _complete_job(out)
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    shown_dialogs = _answer(monkeypatch)

    screen = history_screen.HistoryScreen()
    received = []
    screen.runs_requested.connect(received.append)
    screen._restart(screen._jobs[0], "merge")

    (runs,) = received
    (run,) = runs
    assert (run.kwargs["from_stage"], run.kwargs["force_stage"]) == ("merge", "merge")
    assert run.job_dir == job_dir
    assert "объединение" in run.label
    assert "объединение, экспорт" in shown_dialogs[0].intro_text


def test_history_restart_runs_with_the_settings_changed_in_the_dialog(qapp, isolated, tmp_path, monkeypatch):
    out = tmp_path / "out"
    _complete_job(out)
    isolated().setValue(settings_keys.OUT_DIR, str(out))

    def edit(dialog):
        dialog.field("asr_model").setCurrentText("tiny")
        dialog.field("language").setCurrentText("en")

    shown_dialogs = _answer(monkeypatch, edit=edit)

    screen = history_screen.HistoryScreen()
    received = []
    screen.runs_requested.connect(received.append)
    screen._restart(screen._jobs[0], "transcribe")

    (run,) = received[0]
    assert (run.kwargs["asr_model"], run.kwargs["language"]) == ("tiny", "en")
    assert run.kwargs["force_stage"] == "transcribe"
    # What the job was recorded with is the starting point for everything else.
    assert (run.kwargs["min_speakers"], run.kwargs["max_speakers"]) == (2, 2)
    # Only the stages being recomputed are offered: no speaker range for transcription.
    assert shown_dialogs[0].field("min_speakers") is None
    assert shown_dialogs[0].field("asr_model") is not None


def test_history_restart_without_changes_keeps_the_recorded_settings(qapp, isolated, tmp_path, monkeypatch):
    out = tmp_path / "out"
    _complete_job(out)
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    _answer(monkeypatch)

    screen = history_screen.HistoryScreen()
    received = []
    screen.runs_requested.connect(received.append)
    screen._restart(screen._jobs[0], "transcribe")

    (run,) = received[0]
    assert run.kwargs["language"] == "ru"  # the recorded value, as the job had it
    assert "asr_model" not in run.kwargs  # not recorded: run_pipeline's own default applies


def test_history_restart_of_export_offers_no_settings(qapp, isolated, tmp_path, monkeypatch):
    out = tmp_path / "out"
    _complete_job(out)
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    shown_dialogs = _answer(monkeypatch)

    screen = history_screen.HistoryScreen()
    screen._restart(screen._jobs[0], "export")

    assert shown_dialogs[0].overrides() == {}
    assert all(shown_dialogs[0].field(key) is None for key in ("asr_model", "min_turn_duration", "device"))


def test_history_restart_of_diarization_offers_the_speaker_range_and_merge_setting(
    qapp, isolated, tmp_path, monkeypatch
):
    out = tmp_path / "out"
    _complete_job(out)
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    shown_dialogs = _answer(monkeypatch, edit=lambda dialog: dialog.field("max_speakers").setValue(4))

    screen = history_screen.HistoryScreen()
    received = []
    screen.runs_requested.connect(received.append)
    screen._restart(screen._jobs[0], "diarize")

    dialog = shown_dialogs[0]
    assert all(dialog.field(key) is not None for key in ("min_speakers", "device", "min_turn_duration"))
    assert dialog.field("asr_model") is None
    (run,) = received[0]
    assert (run.kwargs["min_speakers"], run.kwargs["max_speakers"]) == (2, 4)


def test_history_restart_does_nothing_when_declined(qapp, isolated, tmp_path, monkeypatch):
    out = tmp_path / "out"
    job_dir = _complete_job(out)
    _write(job_dir / "speakers.json", {"Speaker_00": "Иван"})
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    _answer(monkeypatch, QDialog.DialogCode.Rejected)

    screen = history_screen.HistoryScreen()
    received = []
    screen.runs_requested.connect(received.append)
    screen._restart(screen._jobs[0], "diarize")

    assert received == []
    assert (job_dir / "speakers.json").exists()


def test_history_pending_diarization_preserves_names_even_if_removed(qapp, isolated, tmp_path, monkeypatch):
    out = tmp_path / "out"
    job_dir = _complete_job(out)
    _write(job_dir / "speakers.json", {"Speaker_00": "Иван"})
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    shown_dialogs = _answer(monkeypatch)

    screen = history_screen.HistoryScreen()
    received = []
    screen.runs_requested.connect(received.append)
    screen._restart(screen._jobs[0], "diarize")

    (runs,) = received
    assert runs[0].kwargs["speakers"] is None
    assert (job_dir / "speakers.json").exists()
    assert not (job_dir / "speakers.before-rediarize.json").exists()
    queue = JobQueue()
    queue.add(runs)
    assert queue.remove_pending(runs[0])
    assert json.loads((job_dir / "speakers.json").read_text(encoding="utf-8")) == {"Speaker_00": "Иван"}
    assert "Имена спикеров будут сброшены" in shown_dialogs[0].intro_text


def test_history_restart_that_redoes_diarization_needs_an_hf_token(qapp, isolated, tmp_path, monkeypatch):
    out = tmp_path / "out"
    job_dir = _complete_job(out)
    _record_source(job_dir, _touch(tmp_path / "call.m4a"))
    _write(job_dir / "speakers.json", {"Speaker_00": "Иван"})
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    shown = _warnings(monkeypatch)
    _answer(monkeypatch)

    screen = history_screen.HistoryScreen()
    received = []
    screen.runs_requested.connect(received.append)
    screen._restart(screen._jobs[0], "diarize")
    screen._restart(screen._jobs[0], "convert")  # new audio makes diarization stale too

    assert received == []
    assert len(shown) == 2 and all("HF-токен" in text for text in shown)
    assert (job_dir / "speakers.json").exists()

    screen._restart(screen._jobs[0], "transcribe")  # diarization stays cached: no token needed
    assert len(received) == 1


def test_history_restart_checks_token_after_choosing_one_on_one(qapp, isolated, tmp_path, monkeypatch):
    out = tmp_path / "out"
    job_dir = _complete_job(out)
    _record_source(job_dir, _touch(tmp_path / "call.wav"))
    meta_path = job_dir / "meta/run.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.setdefault("pipeline_config", {}).update(channel_mode="me-others", my_channel="right", one_on_one=True)
    _write(meta_path, meta)
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    monkeypatch.setattr(history_screen, "hf_token_present", lambda: False)
    warnings = _warnings(monkeypatch)
    screen = history_screen.HistoryScreen()
    received = []
    screen.runs_requested.connect(received.extend)

    _answer(monkeypatch)
    screen._restart(screen._jobs[0], "convert")
    assert len(received) == 1 and received[0].kwargs["one_on_one"] is True
    assert received[0].kwargs["my_channel"] == "right"
    assert warnings == []

    _answer(monkeypatch, edit=lambda dialog: dialog.field("one_on_one").setChecked(False))
    screen._restart(screen._jobs[0], "diarize")
    assert len(received) == 1 and "HF-токен" in warnings[0]


def test_history_restart_of_convert_needs_the_source_file(qapp, isolated, tmp_path, monkeypatch):
    out = tmp_path / "out"
    job_dir = _complete_job(out)
    source = tmp_path / "gone.m4a"
    _record_source(job_dir, source)
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    shown = _warnings(monkeypatch)
    _answer(monkeypatch)

    screen = history_screen.HistoryScreen()
    received = []
    screen.runs_requested.connect(received.append)
    screen._restart(screen._jobs[0], "convert")
    assert received == [] and str(source) in shown[0]

    source.write_bytes(b"x")
    screen._restart(screen._jobs[0], "convert")
    assert len(received) == 1


def test_history_filter_hides_other_files(qapp, isolated, tmp_path):
    out = tmp_path / "out"
    _unfinished_job(out)
    _write(out / "meeting_20260103_000000" / "meta" / "run.json", {"input_path": "D:/m/meeting.mp4"})
    isolated().setValue(settings_keys.OUT_DIR, str(out))

    screen = history_screen.HistoryScreen()
    screen._filter_field.setText("meet")
    hidden = [screen._table.isRowHidden(row) for row in range(screen._table.rowCount())]
    names = [job.input_name for job in screen._jobs]
    assert dict(zip(names, hidden)) == {"meeting.mp4": False, "call.m4a": True}


def _history_job(out: Path, stamp: str, name: str, config=None, stages=0) -> Path:
    """A job folder `<name>_<stamp>` with the first `stages` stages' outputs (5 = finished)."""
    job_dir = out / f"{Path(name).stem}_{stamp}"
    meta = {"input_path": f"D:/calls/{name}"}
    if config is not None:
        meta["pipeline_config"] = config
    _write(job_dir / "meta" / "run.json", meta)
    for artifact in ["audio/normalized.wav", "asr/transcript.json", "diar/diarization.json",
                     "merged/segments.json", "export/result.md"][:stages]:
        _touch(job_dir / artifact)
    return job_dir


@pytest.fixture
def history_out(isolated, tmp_path):
    out = tmp_path / "out"
    cfg = {"language": "ru", "min_speakers": 2, "max_speakers": 2, "asr_model": "small"}
    _history_job(out, "20260105_100000", "alpha.wav", cfg, stages=5)
    _history_job(out, "20260103_100000", "Beta.wav",
                 {"language": "en", "min_speakers": 10, "max_speakers": 10, "asr_model": "large-v3"}, stages=2)
    _history_job(out, "20260104_100000", "gamma.wav", None, stages=0)  # no config: placeholders
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    return out


def _order(screen):
    return [job.input_name for job in screen._jobs]


def _click(screen, column, times=1):
    for _ in range(times):
        screen._table.horizontalHeader().sectionClicked.emit(column)


def test_history_default_order_is_newest_first_with_the_indicator_on_date(qapp, history_out):
    screen = history_screen.HistoryScreen()
    assert _order(screen) == ["alpha.wav", "gamma.wav", "Beta.wav"]
    header = screen._table.horizontalHeader()
    assert (header.sortIndicatorSection(), header.sortIndicatorOrder()) == (0, Qt.SortOrder.DescendingOrder)


def test_history_sorts_by_each_column_with_its_own_type(qapp, history_out):
    screen = history_screen.HistoryScreen()
    _click(screen, 0)  # date: a real time, oldest first
    assert _order(screen) == ["Beta.wav", "gamma.wav", "alpha.wav"]
    _click(screen, 1)  # file, case-insensitive
    assert _order(screen) == ["alpha.wav", "Beta.wav", "gamma.wav"]
    _click(screen, 2)  # language: en, ru; the job without one is last
    assert _order(screen) == ["Beta.wav", "alpha.wav", "gamma.wav"]
    _click(screen, 3)  # speakers as numbers: 2 before 10, no value last
    assert _order(screen) == ["alpha.wav", "Beta.wav", "gamma.wav"]
    _click(screen, 4)  # model: large-v3 < small, no value last
    assert _order(screen) == ["Beta.wav", "alpha.wav", "gamma.wav"]
    _click(screen, 5)  # stages done: 0, 2, 5
    assert _order(screen) == ["gamma.wav", "Beta.wav", "alpha.wav"]


def test_history_second_click_reverses_but_empty_values_stay_last(qapp, history_out):
    screen = history_screen.HistoryScreen()
    _click(screen, 3)
    assert _order(screen) == ["alpha.wav", "Beta.wav", "gamma.wav"]
    _click(screen, 3)
    assert _order(screen) == ["Beta.wav", "alpha.wav", "gamma.wav"]  # 10 before 2, no value still last
    header = screen._table.horizontalHeader()
    assert (header.sortIndicatorSection(), header.sortIndicatorOrder()) == (3, Qt.SortOrder.DescendingOrder)


def test_history_actions_column_is_not_sortable(qapp, history_out):
    screen = history_screen.HistoryScreen()
    _click(screen, 3)
    _click(screen, 6)
    assert _order(screen) == ["alpha.wav", "Beta.wav", "gamma.wav"]
    assert screen._table.horizontalHeader().sortIndicatorSection() == 3


def test_history_sort_is_stable(qapp, isolated, tmp_path):
    out = tmp_path / "out"
    for stamp, name in [("20260101_000000", "a.wav"), ("20260102_000000", "b.wav"), ("20260103_000000", "c.wav")]:
        _history_job(out, stamp, name, {"language": "ru"})
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    screen = history_screen.HistoryScreen()
    _click(screen, 2)  # all equal: the date order (newest first) is kept
    assert _order(screen) == ["c.wav", "b.wav", "a.wav"]
    _click(screen, 2)
    assert _order(screen) == ["c.wav", "b.wav", "a.wav"]


def test_history_rows_match_self_jobs_after_sorting(qapp, history_out):
    screen = history_screen.HistoryScreen()
    _click(screen, 1)
    for row, job in enumerate(screen._jobs):
        assert job.input_name in screen._table.item(row, 1).text()
        assert screen._table.item(row, 0).text() == job.date_label


def test_history_double_click_and_row_actions_use_the_sorted_row(qapp, history_out, monkeypatch):
    other = _history_job(history_out, "20260106_100000", "zeta.wav", {"language": "de"}, stages=5)
    screen = history_screen.HistoryScreen()
    _click(screen, 1)  # alpha, Beta, gamma, zeta
    opened = []
    screen.view_result_requested.connect(opened.append)
    row = _order(screen).index("zeta.wav")
    screen._on_double_click(row, 0)
    assert opened == [other]

    buttons = {b.text(): b for b in screen._table.cellWidget(row, 6).findChildren(QPushButton)}
    buttons["Результат"].click()
    assert opened == [other, other]

    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.StandardButton.Yes)
    buttons["Удалить"].click()
    assert not other.exists()
    assert _order(screen) == ["alpha.wav", "Beta.wav", "gamma.wav"]  # the sort is kept after the refresh


def test_history_filter_works_with_the_sort(qapp, history_out):
    screen = history_screen.HistoryScreen()
    _click(screen, 1)
    screen._filter_field.setText("a.wav")  # alpha.wav, Beta.wav, gamma.wav -> only names with "a.wav"
    shown = [job.input_name for row, job in enumerate(screen._jobs) if not screen._table.isRowHidden(row)]
    assert shown == ["alpha.wav", "Beta.wav", "gamma.wav"]
    screen._filter_field.setText("alpha")
    shown = [job.input_name for row, job in enumerate(screen._jobs) if not screen._table.isRowHidden(row)]
    assert shown == ["alpha.wav"]
    _click(screen, 1)  # re-sorting keeps the filter applied
    shown = [job.input_name for row, job in enumerate(screen._jobs) if not screen._table.isRowHidden(row)]
    assert shown == ["alpha.wav"]


def test_history_selection_survives_refresh_and_resort(qapp, history_out):
    screen = history_screen.HistoryScreen()
    screen._table.selectRow(_order(screen).index("Beta.wav"))
    screen.refresh()
    _click(screen, 1)
    (selected,) = screen._table.selectionModel().selectedRows()
    assert screen._jobs[selected.row()].input_name == "Beta.wav"


def test_history_remembers_sort_and_widths(qapp, history_out):
    screen = history_screen.HistoryScreen()
    _click(screen, 3, times=2)
    screen._table.horizontalHeader().resizeSection(2, 123)
    screen._table.horizontalHeader().resizeSection(1, 321)
    screen._save_widths()

    again = history_screen.HistoryScreen()
    assert _order(again) == ["Beta.wav", "alpha.wav", "gamma.wav"]
    header = again._table.horizontalHeader()
    assert (header.sortIndicatorSection(), header.sortIndicatorOrder()) == (3, Qt.SortOrder.DescendingOrder)
    again.refresh()  # the widths the user set are not touched by a refresh
    assert (header.sectionSize(2), header.sectionSize(1)) == (123, 321)


def test_history_ignores_unusable_saved_sort_and_widths(qapp, history_out, isolated):
    store = isolated()
    for column, order, widths in [
        ("99", "asc", '{"columns": 7, "widths": {"2": "wide"}}'),   # unknown column; not a width
        ("6", "asc", '{"columns": 5, "widths": {"2": 100}}'),    # actions column; another column count
        ("x", "up", "not json"),
        ("1", "sideways", '{"columns": 7, "widths": {"9": 100}}'),
        ("-1", "asc", '{"columns": 7, "widths": {"2": -5}}'),
    ]:
        store.setValue(settings_keys.HISTORY_SORT_COLUMN, column)
        store.setValue(settings_keys.HISTORY_SORT_ORDER, order)
        store.setValue(settings_keys.HISTORY_COLUMN_WIDTHS, widths)
        store.sync()
        screen = history_screen.HistoryScreen()
        assert _order(screen) == ["alpha.wav", "gamma.wav", "Beta.wav"], (column, order)
        assert screen._user_widths == {}, widths


# --- Monitor queue -----------------------------------------------------------------------


class _Wired:
    """A MonitorScreen hooked to a JobQueue the way MainWindow hooks it (its own handlers are used)."""

    def __init__(self, labels, tmp_path):
        from types import SimpleNamespace

        from diarrhizer_gui import main_window
        from diarrhizer_gui.screens.monitor_screen import MonitorScreen

        self.queue = JobQueue()
        self.runs = {label: _run(label, job_dir=str(tmp_path / label)) for label in labels}
        self.queue.add(list(self.runs.values()))
        self.screen = MonitorScreen()
        host = SimpleNamespace(_queue=self.queue, _monitor=self.screen, _update_progress_labels=lambda: None)
        self.screen.queue_reorder_requested.connect(lambda order: main_window.MainWindow._on_queue_reorder(host, order))
        self.screen.queue_remove_requested.connect(lambda item: main_window.MainWindow._on_queue_remove(host, item))

    def start(self, done=(), running=None):
        for label in done:
            self.runs[label].status = DONE
        if running:
            self.runs[running].status = RUNNING
        self.screen.refresh_queue(self.queue.items)

    def shown(self):
        return [self.screen._items[self.screen._queue_list.item(row).data(Qt.ItemDataRole.UserRole)].label
                for row in range(self.screen._queue_list.count())]

    def drop(self, source_row, target_row):
        """What a finished drag leaves in the list, then what the screen does about it."""
        self.screen._queue_list.model().moveRow(QModelIndex(), source_row, QModelIndex(), target_row)
        self.screen._finish_drag()


def _remove_buttons(screen):
    from PySide6.QtWidgets import QToolButton

    rows = []
    for row in range(screen._queue_list.count()):
        widget = screen._queue_list.itemWidget(screen._queue_list.item(row))
        rows.append(widget.findChildren(QToolButton) if widget is not None else [])
    return rows


def test_monitor_drop_reorders_the_waiting_runs_in_the_queue_and_the_list(qapp, tmp_path):
    w = _Wired(["d", "r", "a", "b", "c"], tmp_path)
    w.start(done=["d"], running="r")
    w.drop(4, 2)  # c to the top of the waiting ones
    assert [i.label for i in w.queue.items] == ["d", "r", "c", "a", "b"]
    assert w.shown() == ["d", "r", "c", "a", "b"]
    assert [item.label for item in w.screen._items] == ["d", "r", "c", "a", "b"]


def test_monitor_drop_above_the_running_or_finished_row_is_discarded(qapp, tmp_path):
    w = _Wired(["d", "r", "a", "b"], tmp_path)
    w.start(done=["d"], running="r")
    w.drop(3, 1)  # b above the running row
    assert [i.label for i in w.queue.items] == ["d", "r", "a", "b"]
    assert w.shown() == ["d", "r", "a", "b"]
    w.drop(2, 0)  # a above the finished row
    assert [i.label for i in w.queue.items] == ["d", "r", "a", "b"]
    assert w.shown() == ["d", "r", "a", "b"]
    w.drop(1, 3)  # the running row dragged down
    assert [i.label for i in w.queue.items] == ["d", "r", "a", "b"]
    assert w.shown() == ["d", "r", "a", "b"]


def test_monitor_only_waiting_rows_have_a_remove_button_and_can_be_dragged(qapp, tmp_path):
    w = _Wired(["d", "r", "a", "b"], tmp_path)
    w.start(done=["d"], running="r")
    assert [len(buttons) for buttons in _remove_buttons(w.screen)] == [0, 0, 1, 1]
    flags = [bool(w.screen._queue_list.item(row).flags() & Qt.ItemFlag.ItemIsDragEnabled) for row in range(4)]
    assert flags == [False, False, True, True]


def test_monitor_remove_button_drops_the_run_from_queue_list_and_busy_dirs(qapp, tmp_path):
    w = _Wired(["d", "r", "a", "b"], tmp_path)
    w.start(done=["d"], running="r")
    assert (tmp_path / "a").resolve() in w.queue.busy_job_dirs()
    _remove_buttons(w.screen)[2][0].click()
    assert [i.label for i in w.queue.items] == ["d", "r", "b"]
    assert w.shown() == ["d", "r", "b"]
    assert (tmp_path / "a").resolve() not in w.queue.busy_job_dirs()
    assert w.queue.pending_count() == 1 and w.queue.counts()[CANCELLED] == 0
    assert not w.screen._queue_list.isHidden()
    _remove_buttons(w.screen)[2][0].click()
    assert [i.label for i in w.queue.items] == ["d", "r"]
    _remove_buttons(w.screen)  # no crash with the list hidden: one finished + one running still show two
    w.runs["r"].status = DONE
    w.queue.remove_pending(w.runs["d"])  # not waiting: refused
    assert [i.label for i in w.queue.items] == ["d", "r"]


def test_monitor_list_hides_when_one_item_is_left(qapp, tmp_path):
    w = _Wired(["r", "a"], tmp_path)
    w.start(running="r")
    assert not w.screen._queue_list.isHidden()
    _remove_buttons(w.screen)[1][0].click()
    assert [i.label for i in w.queue.items] == ["r"]
    assert w.screen._queue_list.isHidden()


def test_monitor_drop_after_the_queue_moved_on_touches_only_waiting_runs(qapp, tmp_path):
    w = _Wired(["d", "r", "a", "b", "c"], tmp_path)
    w.start(done=["d"], running="r")
    w.screen._queue_list.dragging = True  # a drag is in progress...
    w.runs["r"].status, w.runs["a"].status = DONE, RUNNING  # ...and the queue moves on under it
    w.screen.refresh_queue(w.queue.items)
    assert w.shown() == ["d", "r", "a", "b", "c"]  # the list is not rebuilt mid-drag
    assert [item.label for item in w.screen._items] == ["d", "r", "a", "b", "c"]
    w.screen._queue_list.dragging = False
    w.drop(4, 2)  # c dropped in front of a, which has just started
    assert [i.label for i in w.queue.items] == ["d", "r", "a", "c", "b"]
    assert w.queue.items[2].status == RUNNING
    assert [item.status for item in w.screen._items] == [DONE, DONE, RUNNING, PENDING, PENDING]
    assert w.shown() == ["d", "r", "a", "c", "b"]


def test_monitor_removing_a_run_that_just_started_changes_nothing(qapp, tmp_path):
    w = _Wired(["r", "a", "b"], tmp_path)
    w.start(running="r")
    buttons = _remove_buttons(w.screen)
    w.runs["r"].status, w.runs["a"].status = DONE, RUNNING  # started before the click arrived
    buttons[1][0].click()
    assert [i.label for i in w.queue.items] == ["r", "a", "b"]
    assert w.shown() == ["r", "a", "b"]
    assert [len(b) for b in _remove_buttons(w.screen)] == [0, 0, 1]


def test_monitor_double_click_still_opens_a_finished_run(qapp, tmp_path):
    w = _Wired(["d", "r", "a"], tmp_path)
    w.start(done=["d"], running="r")
    opened = []
    w.screen.view_result_requested.connect(opened.append)
    w.screen._on_queue_double_click(w.screen._queue_list.item(0))
    assert opened == [tmp_path / "d"]
    w.screen._on_queue_double_click(w.screen._queue_list.item(2))  # a waiting row: nothing
    assert opened == [tmp_path / "d"]


# --- Result ------------------------------------------------------------------------------

SEGMENTS = [
    {"start": 0.0, "end": 2.0, "speaker_id": "SPEAKER_00", "text": "Привет."},
    {"start": 2.2, "end": 9.0, "speaker_id": "SPEAKER_00", "text": "Как дела?"},
    {"start": 9.5, "end": 20.0, "speaker_id": "SPEAKER_01", "text": "Хорошо <спасибо>."},
]


def test_transcript_html_groups_turns_links_timestamps_and_escapes():
    page = result_screen.build_transcript_html(SEGMENTS, {"Speaker_00": "Иван"})
    assert page.count("<p ") == 2
    assert 'href="t:0.000"' in page and 'href="t:9.500"' in page
    assert "Иван:" in page
    assert "&lt;спасибо&gt;" in page


def test_transcript_plain_text_matches_result_txt_lines():
    text = result_screen.transcript_plain_text(SEGMENTS, {"Speaker_01": "Мария"})
    assert text.splitlines()[0] == "[00:00:00 → 00:00:09] Speaker_00: Привет. Как дела?"
    assert "Мария: Хорошо <спасибо>." in text


def test_sample_range_is_the_longest_segment_capped():
    assert result_screen.sample_range(SEGMENTS, "Speaker_01") == (9.5, 9.5 + result_screen.SAMPLE_SECONDS)
    assert result_screen.sample_range(SEGMENTS, "Speaker_00") == (2.2, 9.0)
    assert result_screen.sample_range(SEGMENTS, "Speaker_05") is None


def _finished_job(tmp_path: Path) -> Path:
    job_dir = tmp_path / "out" / "call_20260101_000000"
    _write(job_dir / "merged" / "segments.json", {"segments": SEGMENTS})
    _write(job_dir / "meta" / "run.json", {
        "input_path": str(tmp_path / "call.wav"),
        "pipeline_config": {"language": "ru", "device": "cpu", "min_speakers": 2, "max_speakers": 2},
    })
    return job_dir


def test_reexport_renders_names_with_the_recorded_settings(tmp_path):
    job_dir = _finished_job(tmp_path)
    result_screen.reexport(job_dir, {"Speaker_00": "Иван"})
    text = (job_dir / "export" / "result.txt").read_text(encoding="utf-8")
    assert "Language: ru" in text
    assert "Иван: Привет. Как дела?" in text
    assert (job_dir / "export" / "result.srt").exists()


def test_result_screen_saves_names_and_reexports(qapp, tmp_path):
    job_dir = _finished_job(tmp_path)
    screen = result_screen.ResultScreen()
    screen.load(job_dir)

    assert set(screen._speaker_fields) == {"Speaker_00", "Speaker_01"}
    assert not screen._save_button.isEnabled()
    screen._speaker_fields["Speaker_01"].setText("Мария")
    assert screen._save_button.isEnabled()
    screen._save_names()

    assert json.loads((job_dir / "speakers.json").read_text(encoding="utf-8")) == {"Speaker_01": "Мария"}
    assert "Мария: Хорошо" in (job_dir / "export" / "result.txt").read_text(encoding="utf-8")
    assert not screen._save_button.isEnabled()
    # No audio in this job: playback is unavailable, not broken.
    assert not screen._player_bar.isVisible()


def test_result_enrolls_and_reviews_voice_names_before_export(qapp, tmp_path, monkeypatch):
    import shutil

    from PySide6.QtCore import QObject, Signal
    from PySide6.QtWidgets import QMenu

    from diarrhizer.projects import ensure_scope
    from diarrhizer.voice_profiles import read_voice_profiles

    class VoiceProcess(QObject):
        message = Signal(object)
        exited = Signal(int)

        def __init__(self, _target, args, parent):
            super().__init__(parent)
            self.speakers = args[1]
            self.killed = False

        def start(self):
            pass

        def kill(self):
            self.killed = True

        def finish(self, embeddings):
            self.message.emit(("finished", embeddings))
            self.exited.emit(0)

    monkeypatch.setattr(result_screen, "ChildProcess", VoiceProcess)
    source = _finished_job(tmp_path)
    team = ensure_scope(tmp_path / "library", "Project", "Team")
    enrolled, incoming = team / "enrolled", team / "incoming"
    for job in (enrolled, incoming):
        shutil.copytree(source, job)
        (job / "diar").mkdir(exist_ok=True)
        (job / "diar/diarization.json").write_text('{"segments": []}', encoding="utf-8")

    screen = result_screen.ResultScreen()
    assert screen.load(enrolled)
    field = screen._speaker_fields["Speaker_00"]
    field.setText("Мария")
    menu = QMenu()
    screen._roster_menu(menu, field)
    action = next(item for item in menu.actions() if item.text() == "Сохранить голос в профиль")
    assert action.isEnabled()
    action.trigger()
    assert screen._voice_worker.speakers == ["Speaker_00"]
    screen._voice_worker.finish({"Speaker_00": [1.0, 0.0]})
    assert set(read_voice_profiles(team)) == {"Мария"}
    assert not (enrolled / "speakers.json").exists()
    screen._save_button.click()

    assert screen.load(incoming)
    screen._voice_button.click()
    screen._voice_worker.finish({"Speaker_01": [1.0, 0.0], "Speaker_00": [0.0, 1.0]})
    suggested = screen._voice_match_buttons["Speaker_01"]
    assert not suggested.isHidden()
    assert screen._speaker_fields["Speaker_01"].text() == ""
    suggested.click()
    assert screen._speaker_fields["Speaker_01"].text() == "Мария"
    assert not (incoming / "speakers.json").exists()
    screen._speaker_fields["Speaker_01"].setText("Мария С.")
    screen._save_button.click()
    assert json.loads((incoming / "speakers.json").read_text(encoding="utf-8")) == {"Speaker_01": "Мария С."}
    assert "Мария С.: Хорошо" in (incoming / "export/result.txt").read_text(encoding="utf-8")

    screen._voice_button.click()
    pending = screen._voice_worker
    screen._voice_button.click()
    assert pending.killed
    pending.finish({"Speaker_00": [1.0, 0.0]})
    assert screen._voice_match_buttons["Speaker_00"].isHidden()


def test_result_shows_names_found_during_diarization_for_review(qapp, tmp_path):
    from diarrhizer.pipeline.voice_refinement import job_voice_references, voice_reference_key
    from diarrhizer.voice_profiles import save_voice_sample

    job = _finished_job(tmp_path)
    save_voice_sample(job.parent, job, "Speaker_01", "Мария", [1.0, 0.0])
    _write(job / "diar/diarization.json", {"segments": []})
    _write(job / "merged/segments.json", {"segments": SEGMENTS, "metadata": {"voice_suggestions": {
        "reference_key": voice_reference_key(job_voice_references(job)),
        "matches": {"Speaker_01": {"name": "Мария", "score": 0.9}},
    }}})

    screen = result_screen.ResultScreen()
    assert screen.load(job)
    assert screen._voice_worker is None
    assert screen._voice_match_buttons["Speaker_00"].isHidden()
    assert not screen._voice_match_buttons["Speaker_01"].isHidden()
    assert screen._speaker_fields["Speaker_01"].text() == ""
    screen._voice_match_buttons["Speaker_01"].click()
    assert screen._speaker_fields["Speaker_01"].text() == "Мария"
    assert not (job / "speakers.json").exists()


def test_voice_review_confirms_one_reply_and_keeps_unaligned_hint_for_editor(qapp, tmp_path, monkeypatch):
    from diarrhizer.pipeline.voice_refinement import (
        job_voice_references,
        voice_reference_key,
    )
    from diarrhizer.transcript import load_transcript
    from diarrhizer.voice_profiles import save_voice_sample

    job = _finished_job(tmp_path)
    save_voice_sample(job.parent, job, "Speaker_01", "Мария", [1., 0.])
    _write(job / "diar/diarization.json", {"segments": []})
    word = {"word": "Да.", "start": .1, "end": .9, "speaker_id": "Speaker_01"}
    first = {"start": 0, "end": 1, "speaker_id": "Speaker_01", "text": "Да.", "words": [word]}
    second = {**SEGMENTS[2], "alignment_warning": "uncertain"}
    unrelated = {**SEGMENTS[1], "speaker_id": "Speaker_04"}
    hints = [{"speaker": "Speaker_01", "name": "Мария", "score": .62, "start": t, "end": t + 1.2}
             for t in (0, 10)]
    _write(job / "merged/segments.json", {"segments": [first, unrelated, second], "metadata": {"voice_suggestions": {
        "reference_key": voice_reference_key(job_voice_references(job)), "review": hints,
        "matches": {"Speaker_04": {"name": "Мария", "score": .87}},
    }}})
    screen = result_screen.ResultScreen()
    assert screen.load(job)
    assert not screen._review_button.isHidden() and len(screen._voice_reviews) == 2
    assert screen._voice_match_buttons["Speaker_01"].isHidden()
    play = []
    monkeypatch.setattr(screen, "_play_from", lambda a, b: play.append((a, b)))
    dialog = result_screen.VoiceReviewDialog
    monkeypatch.setattr(dialog, "exec", lambda d: d.DialogCode.Rejected)
    screen._review_button.click()
    assert not (job / "speakers.json").exists() and load_transcript(job).manual is None

    def accept(d):
        assert d.current.text == "Да." and d.name.text() == "Мария"
        d._play(0)
        d.choice.setCurrentIndex(1)
        assert not d.confirm.isEnabled()
        d.choice.setCurrentIndex(0)
        d.name.setText("Маша")
        d.confirm.click()
        return d.result()

    monkeypatch.setattr(dialog, "exec", accept)
    screen._review_button.click()
    assert play == [(0, 1.2)]
    transcript = load_transcript(job)
    assert transcript.source == [first, unrelated, second]
    assert transcript.segments[0]["speaker_id"] == transcript.segments[0]["words"][0]["speaker_id"] == "Speaker_02"
    assert transcript.segments[1:] == [unrelated, second]
    assert not screen._voice_match_buttons["Speaker_04"].isHidden()
    assert json.loads((job / "speakers.json").read_text(encoding="utf-8")) == {"Speaker_02": "Маша"}
    assert "Маша: Да." in (job / "export/result.txt").read_text(encoding="utf-8")
    assert len(screen._voice_reviews) == 1

    def edit(d):
        assert not d.confirm.isEnabled()
        d.edit.click()
        return d.result()

    monkeypatch.setattr(dialog, "exec", edit)
    screen._review_button.click()
    assert screen._editor.table.currentRow() == 2 and not screen._editor.dirty
    assert screen._review_button.isHidden()


def test_voice_review_rechecks_profiles_before_saving(qapp, tmp_path, monkeypatch):
    from diarrhizer.pipeline.voice_refinement import (
        job_voice_references,
        voice_reference_key,
    )
    from diarrhizer.voice_profiles import save_voice_sample

    job = _finished_job(tmp_path)
    save_voice_sample(job.parent, job, "Speaker_03", "Борис", [1., 0.])
    _write(job / "diar/diarization.json", {"segments": []})
    hint = {"start": 0, "end": 1.2, "speaker": "Speaker_01", "name": "Борис", "score": .60}
    segment = {"start": 0, "end": 1, "speaker_id": "Speaker_01", "text": "Да.",
               "words": [{"word": "Да.", "start": 0, "end": .9, "speaker_id": "Speaker_01"}]}
    _write(job / "merged/segments.json", {"segments": [segment], "metadata": {"voice_suggestions": {
        "reference_key": voice_reference_key(job_voice_references(job)), "review": [hint],
    }}})
    screen = result_screen.ResultScreen()
    assert screen.load(job)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, message: warnings.append(message))

    def replace_before_saving(dialog):
        save_voice_sample(job.parent, job, "Speaker_03", "Борис", [0., 1.])
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(result_screen.VoiceReviewDialog, "exec", replace_before_saving)
    screen._review_button.click()
    assert warnings and "изменились" in warnings[0]
    assert not (job / "edits/transcript.json").exists()
    assert not (job / "speakers.json").exists()
    assert screen.load(job) and screen._review_button.isHidden()


def test_project_job_planning_is_read_only(qapp, isolated, tmp_path):
    out = tmp_path / "new-library"
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    media = _touch(tmp_path / "call.wav")
    screen = new_job_screen.NewJobScreen()
    screen._mode_combo.setCurrentIndex(screen._mode_combo.findData("asr_only"))
    screen._project_panel.project.setCurrentText("Project")
    screen._project_panel.team.setCurrentText("Coders")
    screen._project_panel.template.setText("PROJECT-TEAM-CUSTOM")
    screen._project_panel.custom.setText("daily")
    screen.add_paths([media])
    received = []
    screen.runs_requested.connect(received.append)
    screen._emit_run_requested()
    run = received[0][0]
    assert run.kwargs["project"] == "Project"
    assert run.kwargs["team"] == "Coders"
    assert run.kwargs["naming_template"] == "PROJECT-TEAM-CUSTOM"
    assert run.kwargs["custom"] == "daily"
    assert not out.exists()


def test_new_job_proposes_per_file_times_and_manual_or_now_values_win(qapp, isolated, tmp_path):
    from datetime import datetime
    a = _touch(tmp_path / "call 2020-05-06 07-08-09.wav")
    b = _touch(tmp_path / "call 2021-02-03 12-13-14.wav")
    screen = new_job_screen.NewJobScreen()
    screen._mode_combo.setCurrentIndex(screen._mode_combo.findData("asr_only"))
    screen.add_paths([a, b])
    assert screen._recording.value() == "2020-05-06T07:08:09"
    screen._files.setCurrentItem(screen._files.item(1))
    assert screen._recording.value() == "2021-02-03T12:13:14"
    screen._recording.set_value("2018-09-10T11:12:13", emit=True)
    assert screen._recording_times[str(a)] == "2020-05-06T07:08:09"
    assert screen._recording_times[str(b)] == "2018-09-10T11:12:13"
    screen._recording.from_filename()
    assert screen._recording_times[str(b)] == "2021-02-03T12:13:14"
    screen._recording._now.click()
    assert abs((datetime.fromisoformat(screen._recording_times[str(b)]) - datetime.now()).total_seconds()) < 3
    screen._recording.set_value("2018-09-10T11:12:13", emit=True)
    received = []
    screen.runs_requested.connect(received.append)
    screen._emit_run_requested()
    assert [run.kwargs["recorded_at"] for run in received[0]] == ["2020-05-06T07:08:09", "2018-09-10T11:12:13"]


def test_new_job_input_format_updates_proposal_until_explicitly_applied(qapp, isolated, tmp_path):
    media = _touch(tmp_path / "call 02_10_26_15-04-33.wav")
    screen = new_job_screen.NewJobScreen()
    screen._mode_combo.setCurrentIndex(screen._mode_combo.findData("asr_only"))
    screen.add_paths([media])
    editor = screen._recording
    editor.set_value("2018-09-10T11:12:13", emit=True)
    editor._format.setText("DD_MM_YY_HH-mm-SS")
    assert editor._proposal.isEnabled()
    assert "2026-10-02 15:04:33" in editor.hint.text()
    assert screen._recording_times[str(media)] == "2018-09-10T11:12:13"
    screen._project_panel.template.setText("DD.MM.YYYY_HH-mm-SS")
    assert "10.09.2018_11-12-13" in screen._project_panel.preview.text()
    editor._proposal.click()
    assert editor.value() == "2026-10-02T15:04:33"
    assert screen._recording_times[str(media)] == "2026-10-02T15:04:33"
    assert "02.10.2026_15-04-33" in screen._project_panel.preview.text()
    editor._format.setText("DD_mm_YY_HH-mm-SS")
    assert not editor._proposal.isEnabled()
    assert "MM (месяц)" in editor.hint.text()
    assert editor.value() == "2026-10-02T15:04:33"
    received = []
    screen.runs_requested.connect(received.append)
    screen._emit_run_requested()
    assert received[0][0].kwargs["recorded_at"] == "2026-10-02T15:04:33"


@pytest.mark.parametrize("template", ["DD.MM.YYYY_HH-mm-SS", "DD_MM_YY_HH-mm-SS", "{{date}}-{{time}}"])
def test_date_name_action_preserves_complete_atomic_templates(qapp, isolated, tmp_path, template):
    from diarrhizer_gui.screens.move_jobs_dialog import MoveJobsDialog
    job = _finished_job(tmp_path)
    dialog = MoveJobsDialog(None, tmp_path / "out", 1, jobs=[job])
    dialog._template.setText(template)
    dialog.edit_recording()
    assert dialog._template.text() == template
    dialog._recording.set_value("2026-10-02T15:04:33", emit=True)
    assert "15" in dialog._names_preview.toPlainText()
    dialog.show()
    qapp.processEvents()
    assert dialog._recording.edit.height() >= dialog._recording.edit.minimumSizeHint().height()
    assert dialog._recording._format.height() >= dialog._recording._format.minimumSizeHint().height()
    dialog.close()


def test_history_date_name_action_previews_and_applies_time_in_place(qapp, isolated, tmp_path, monkeypatch):
    from diarrhizer.projects import read_config
    job = _finished_job(tmp_path)
    root = tmp_path / "out"
    isolated().setValue(settings_keys.OUT_DIR, str(root))
    screen = history_screen.HistoryScreen()
    screen._select_job_paths({job})
    assert screen._rename_button.isEnabled()
    def accept(dialog):
        assert dialog._recording_override.isChecked()
        assert dialog._rename.isChecked()
        dialog._recording.set_value("2018-09-10T11:12:13", emit=True)
        dialog._template.setText("YYYY_MM_DD-HH_mm_SS-CUSTOM")
        dialog._custom.setText("Call")
        assert "2018_09_10-11_12_13-Call" in dialog._names_preview.toPlainText()
        assert job.exists()
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(history_screen.MoveJobsDialog, "exec", accept)
    screen._rename_selected()
    renamed = root / "2018_09_10-11_12_13-Call"
    assert renamed.is_dir() and not job.exists()
    data = read_config(renamed / "job.json")
    assert data["recorded_at"] == "2018-09-10T11:12:13"
    assert data["created_at"] == "2026-01-01T00:00:00"
    assert "11:12:13" in screen._jobs[0].date_label


def test_cancel_date_edit_does_not_change_existing_job(qapp, isolated, tmp_path, monkeypatch):
    job = _finished_job(tmp_path)
    isolated().setValue(settings_keys.OUT_DIR, str(tmp_path / "out"))
    screen = history_screen.HistoryScreen()
    screen._select_job_paths({job})
    before = {str(file.relative_to(job)): file.read_bytes() for file in job.rglob("*") if file.is_file()}
    def cancel(dialog):
        dialog._recording.set_value("2018-09-10T11:12:13", emit=True)
        return QDialog.DialogCode.Rejected
    monkeypatch.setattr(history_screen.MoveJobsDialog, "exec", cancel)
    screen._rename_selected()
    assert {str(file.relative_to(job)): file.read_bytes() for file in job.rglob("*") if file.is_file()} == before


def test_project_busy_includes_unallocated_pending_jobs(tmp_path):
    from types import SimpleNamespace
    from diarrhizer_gui.main_window import MainWindow
    queue = JobQueue()
    queue.add([QueuedRun("full", {"out_dir": tmp_path, "project": "Project", "team": "Coders"}, "call")])
    host = SimpleNamespace(_queue=queue)
    assert MainWindow._is_job_busy(host, tmp_path / "Project")
    assert MainWindow._is_job_busy(host, tmp_path / "Project" / "Coders")
    assert not MainWindow._is_job_busy(host, tmp_path / "Project" / "Designers")


def test_scope_move_relocates_result_and_finished_queue_paths(qapp, isolated, tmp_path):
    from types import SimpleNamespace
    from diarrhizer_gui.main_window import MainWindow
    queue = JobQueue()
    old = tmp_path / "Project"
    new = tmp_path / "Renamed"
    run = QueuedRun("full", {"job_dir": old / "Coders" / "call", "out_dir": old / "Coders"}, "call", status=DONE)
    queue.add([run])
    screen = new_job_screen.NewJobScreen()
    panel = screen._project_panel
    host = SimpleNamespace(_queue=queue, _result=SimpleNamespace(_job_dir=run.job_dir, _roster_dir=old / "Coders"),
                           _monitor=SimpleNamespace(_result_job_dir=run.job_dir),
                           _new_job=SimpleNamespace(_project_panel=panel))
    MainWindow._scope_renamed(host, old, new)
    assert run.job_dir == new / "Coders" / "call"
    assert host._result._job_dir == run.job_dir
    assert host._result._roster_dir == new / "Coders"
    assert host._monitor._result_job_dir == run.job_dir


def test_project_history_tree_and_independent_grouping(qapp, isolated, tmp_path):
    from diarrhizer.projects import reserve_job
    out = tmp_path / "out"
    reserve_job(out, Path("a.wav"), project="Project", team="Coders")
    reserve_job(out, Path("b.wav"), project="Project", team="")
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    screen = history_screen.HistoryScreen()
    assert screen._group_projects.isChecked() and screen._group_teams.isChecked()
    assert screen._tree.topLevelItemCount() == 1
    project = screen._tree.topLevelItem(0)
    assert project.text(0) == "Project" and project.childCount() == 2
    screen._group_teams.setChecked(False)
    assert screen._tree.topLevelItem(0).childCount() == 2
    assert screen._tree.topLevelItem(0).child(0).data(0, Qt.ItemDataRole.UserRole + 1) == "job"
    screen._group_projects.setChecked(False)
    assert screen._table.rowCount() == 2
    screen._group_teams.setChecked(True)
    assert screen._tree.topLevelItemCount() == 2
    screen._filter_field.setText("Coders")
    assert screen._tree.topLevelItemCount() == 1


def _move_history_jobs(out):
    from diarrhizer.projects import reserve_job
    return [reserve_job(out, Path(f"{name}.wav"), project=project, team=team,
                        naming_template="CUSTOM", custom=name)
            for name, project, team in (("alpha", "First", "Coders"),
                                       ("beta", "First", "Coders"), ("gamma", "Other", "Team"))]


def _choose_move(monkeypatch, project, team="", after=None):
    def choose(dialog):
        dialog._project.setCurrentText(project)
        dialog._team.setCurrentText(team)
        if after:
            after()
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(history_screen.MoveJobsDialog, "exec", choose)


def test_history_multiselection_survives_refresh_sort_and_group_changes(qapp, isolated, tmp_path):
    out = tmp_path / "out"
    a, b, c = _move_history_jobs(out)
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    screen = history_screen.HistoryScreen()
    screen._select_job_paths({a, c})
    screen.refresh()
    screen._on_header_clicked(1)
    assert screen._selected_job_paths() == {a, c}
    screen._group_teams.setChecked(False)
    assert screen._selected_job_paths() == {a, c}
    screen._group_projects.setChecked(False)
    assert screen._selected_job_paths() == {a, c}
    assert len(screen._table.selectionModel().selectedRows()) == 2
    assert screen._jobs[screen._table.currentRow()].job_dir in {a, c}
    screen._group_teams.setChecked(True)
    assert screen._selected_job_paths() == {a, c}
    assert screen._selection_label.text() == "Выбрано: 2"
    assert Path(screen._tree.currentItem().data(0, Qt.ItemDataRole.UserRole)) in {a, c}


def test_history_group_selection_deduplicates_jobs_and_respects_filter(qapp, isolated, tmp_path):
    out = tmp_path / "out"
    a, b, c = _move_history_jobs(out)
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    screen = history_screen.HistoryScreen()
    screen._tree.selectAll()
    assert screen._selected_job_paths() == {a, b, c}
    screen._filter_field.setText("Coders")
    screen._tree.selectAll()
    assert screen._selected_job_paths() == {a, b}
    screen._tree.clearSelection()
    group = screen._tree.topLevelItem(0)
    group.setSelected(True)
    group.child(0).child(0).setSelected(True)
    assert screen._selected_job_paths() == {a, b}
    assert screen._selection_label.text() == "Выбрано: 2"


@pytest.mark.parametrize("grouped", [True, False])
def test_history_moves_only_selected_visible_jobs(qapp, isolated, tmp_path, monkeypatch, grouped):
    out = tmp_path / "out"
    a, b, c = _move_history_jobs(out)
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    screen = history_screen.HistoryScreen()
    if not grouped:
        screen._group_projects.setChecked(False)
        screen._group_teams.setChecked(False)
    screen._select_job_paths({a, c})
    screen._filter_field.setText("Coders")  # gamma is excluded from the transfer in either view.
    received = []
    screen.jobs_moved.connect(received.append)
    _choose_move(monkeypatch, "New", "Designers")
    screen._move_selected()
    assert received == [{a: out / "New" / "Designers" / a.name}]
    assert b.exists() and c.exists() and not a.exists()
    assert (out / "New" / "Designers" / a.name / "job.json").exists()


def test_internal_drop_emits_frozen_paths_and_ignores_job_or_external_targets(qapp, monkeypatch):
    from types import SimpleNamespace
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QTreeWidgetItem
    paths = {Path("one"), Path("two")}
    tree = history_screen.JobTree(lambda: paths)
    group = QTreeWidgetItem(["Team"])
    group.setData(0, Qt.ItemDataRole.UserRole + 2, ("Project", "Team"))
    leaf = QTreeWidgetItem(["Job"])
    tree.addTopLevelItem(group)
    group.addChild(leaf)
    received = []
    tree.move_dropped.connect(lambda p, project, team: received.append((p, project, team)))
    accepted, ignored = [], []
    event = SimpleNamespace(source=lambda: tree, position=lambda: QPointF(0, 0),
                            acceptProposedAction=lambda: accepted.append(True), ignore=lambda: ignored.append(True))
    tree._drag_paths = set(paths)
    monkeypatch.setattr(tree, "itemAt", lambda pos: group)
    tree.dropEvent(event)
    tree._drag_paths = set()
    qapp.processEvents()
    assert received == [(paths, "Project", "Team")]
    assert accepted == [True]
    tree._drag_paths = paths
    monkeypatch.setattr(tree, "itemAt", lambda pos: leaf)
    tree.dropEvent(event)
    event.source = lambda: None
    monkeypatch.setattr(tree, "itemAt", lambda pos: group)
    tree.dropEvent(event)
    assert len(ignored) == 2


def test_drop_on_empty_team_opens_rename_preview_and_executes_same_plan(qapp, isolated, tmp_path, monkeypatch):
    from diarrhizer.projects import ensure_scope, read_config, save_scope
    root = tmp_path / "out"
    a, b, _ = _move_history_jobs(root)
    target = ensure_scope(root, "Mobile", "Developers")
    save_scope(target, {"naming_template": "PROJECT-TEAM-CUSTOM"})
    isolated().setValue(settings_keys.OUT_DIR, str(root))
    screen = history_screen.HistoryScreen()
    groups = [screen._tree.topLevelItem(i) for i in range(screen._tree.topLevelItemCount())]
    mobile = next(item for item in groups if item.text(0) == "Mobile")
    assert screen._tree.drop_destination(mobile.child(0)) == ("Mobile", "Developers")
    def accept(dialog):
        assert dialog.destination() == ("Mobile", "Developers")
        dialog._rename.setChecked(True)
        dialog._custom.setText("daily")
        assert "Mobile-Developers-daily_2" in dialog._names_preview.toPlainText()
        assert a.exists() and b.exists()
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(history_screen.MoveJobsDialog, "exec", accept)
    screen._drop_jobs({a, b}, "Mobile", "Developers")
    assert not a.exists() and not b.exists()
    assert read_config(target / "Mobile-Developers-daily" / "job.json")["title"] == "Mobile-Developers-daily"
    assert (target / "Mobile-Developers-daily_2").is_dir()


def test_move_dialog_cancel_is_read_only_and_lists_existing_teams(qapp, isolated, tmp_path, monkeypatch):
    out = tmp_path / "out"
    a, _, _ = _move_history_jobs(out)
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    screen = history_screen.HistoryScreen()
    screen._select_job_paths({a})
    def cancel(dialog):
        assert "Coders" in [dialog._team.itemText(i) for i in range(dialog._team.count())]
        dialog._project.setCurrentText("Not created")
        dialog._team.setCurrentText("Nor this")
        return QDialog.DialogCode.Rejected
    monkeypatch.setattr(history_screen.MoveJobsDialog, "exec", cancel)
    received = []
    screen.jobs_moved.connect(received.append)
    screen._move_selected()
    assert a.exists() and not (out / "Not created").exists()
    assert received == []


def test_history_checks_busy_selection_again_after_destination_dialog(qapp, isolated, tmp_path, monkeypatch):
    out = tmp_path / "out"
    a, b, _ = _move_history_jobs(out)
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    busy = []
    screen = history_screen.HistoryScreen(is_busy=lambda path: path in busy)
    screen._select_job_paths({a, b})
    assert screen._move_button.isEnabled()
    warnings = _warnings(monkeypatch)
    _choose_move(monkeypatch, "New", "Team", after=lambda: busy.append(b))
    screen._move_selected()
    assert a.exists() and b.exists() and not (out / "New").exists()
    assert warnings and "ожидающие" in warnings[0]
    screen._select_job_paths({a, b})
    assert not screen._move_button.isEnabled()


def test_moving_open_result_keeps_unsaved_names_and_refreshes_team(qapp, isolated, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from diarrhizer.projects import change_participant, ensure_scope, participants
    from diarrhizer_gui.main_window import MainWindow
    job = _finished_job(tmp_path)
    root = tmp_path / "out"
    target = ensure_scope(root, "New", "Designers")
    change_participant(target, "Bob")
    isolated().setValue(settings_keys.OUT_DIR, str(root))
    result = result_screen.ResultScreen()
    result.load(job)
    result._speaker_fields["Speaker_00"].setText("Unsaved Alice")
    new_job = new_job_screen.NewJobScreen()
    queue = JobQueue()
    queued = QueuedRun("full", {"job_dir": job, "out_dir": job.parent}, "old", status=DONE)
    queue.add([queued])
    host = SimpleNamespace(_queue=queue, _result=result, _new_job=new_job,
                           _monitor=SimpleNamespace(_result_job_dir=job))
    host._scope_renamed = lambda a, b: MainWindow._scope_renamed(host, a, b)
    history = history_screen.HistoryScreen()
    history.jobs_moved.connect(lambda moved: MainWindow._jobs_moved(host, moved))
    history._select_job_paths({job})
    _choose_move(monkeypatch, "New", "Designers")
    history._move_selected()
    destination = target / job.name
    assert result._job_dir == queued.job_dir == host._monitor._result_job_dir == destination
    assert queued.kwargs["out_dir"] == target
    assert result._roster_dir == target
    assert result._speaker_fields["Speaker_00"].text() == "Unsaved Alice"
    assert result._save_button.isEnabled()
    assert result._speaker_fields["Speaker_00"].completer().model().stringList() == ["Bob"]
    assert participants(target) == ["Bob"]
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Discard)


def test_result_speaker_roster_requires_explicit_add_and_preserves_typed_names(qapp, tmp_path):
    import shutil
    from diarrhizer.projects import reserve_job, change_participant, participants
    source = _finished_job(tmp_path)
    job = reserve_job(tmp_path / "library", Path("call.wav"), project="Project", team="Coders")
    shutil.copytree(source, job, dirs_exist_ok=True)
    change_participant(job.parent, "Alice")
    screen = result_screen.ResultScreen()
    screen.load(job)
    field = screen._speaker_fields["Speaker_00"]
    assert field.completer().model().stringList() == ["Alice"]
    from PySide6.QtWidgets import QMenu
    menu = QMenu()
    screen._roster_menu(menu, field)
    menu.actions()[0].trigger()
    assert field.text() == "Alice"
    field.setText("Мария")
    screen._save_names()
    assert participants(job.parent) == ["Alice"]
    screen._roster_buttons["Speaker_00"].click()
    assert participants(job.parent) == ["Alice", "Мария"]
    screen._roster_menu(menu, field)
    menu.actions()[-1].menu().actions()[0].trigger()
    assert participants(job.parent) == ["Мария"]
    assert field.text() == "Мария"
    assert field.completer().model().stringList() == ["Мария"]


def _pump(ms: int) -> None:
    from PySide6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def test_leaving_the_result_screen_releases_the_audio_file(qapp, tmp_path):
    pytest.importorskip("PySide6.QtMultimedia")
    import wave

    job_dir = _finished_job(tmp_path)
    wav_path = job_dir / "audio" / "normalized.wav"
    wav_path.parent.mkdir(parents=True)
    with wave.open(str(wav_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16000)

    screen = result_screen.ResultScreen()
    screen.load(job_dir)
    screen.show()
    _pump(800)
    assert not screen._player_bar.isHidden()

    screen.hide()
    _pump(300)
    wav_path.unlink()  # would raise PermissionError while the player held it
    assert not wav_path.exists()

    # Take the player down here, on this thread, now. Left to the garbage collector it was destroyed at
    # some arbitrary later moment - possibly inside another thread of another test - and QtMultimedia's
    # FFmpeg threads then aborted the whole test run ("Fatal Python error: Aborted", exit code 3).
    screen.deleteLater()
    del screen
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()
    _pump(300)


def test_unopened_result_has_no_unsaved_names_prompt(qapp, monkeypatch):
    screen = result_screen.ResultScreen()
    monkeypatch.setattr(QMessageBox, "exec", lambda *args: pytest.fail("no job was opened or edited"))
    assert not screen._save_button.isEnabled()
    assert screen._names_settled("close")
    screen.deleteLater()


def test_result_screen_ignores_unchanged_ids_saved_by_older_versions(qapp, tmp_path):
    job_dir = _finished_job(tmp_path)
    _write(job_dir / "speakers.json", {"Speaker_00": "Speaker_00", "SPEAKER_01": "Мария"})
    screen = result_screen.ResultScreen()
    screen.load(job_dir)
    assert screen._speaker_fields["Speaker_00"].text() == ""
    assert screen._speaker_fields["Speaker_01"].text() == "Мария"


@pytest.mark.parametrize("choice", ["Отмена", "Сохранить", "Продолжить без сохранения"])
def test_switching_result_settles_unsaved_names(qapp, tmp_path, monkeypatch, choice):
    first = _finished_job(tmp_path / "first")
    second = _finished_job(tmp_path / "second")
    screen = result_screen.ResultScreen()
    screen.load(first)
    screen._speaker_fields["Speaker_00"].setText("Иван")

    def answer(box):
        next(button for button in box.buttons() if button.text() == choice).click()
    monkeypatch.setattr(QMessageBox, "exec", answer)
    assert screen.load(second) is (choice != "Отмена")
    if choice == "Отмена":
        assert screen._job_dir == first and screen._speaker_fields["Speaker_00"].text() == "Иван"
    else:
        assert screen._job_dir == second
    assert (first / "speakers.json").exists() is (choice == "Сохранить")


def test_saving_failure_keeps_dirty_names_and_prevents_navigation(qapp, tmp_path, monkeypatch):
    job = _finished_job(tmp_path)
    screen = result_screen.ResultScreen()
    screen.load(job)
    screen._speaker_fields["Speaker_00"].setText("Иван")
    monkeypatch.setattr(QMessageBox, "exec", lambda box: next(b for b in box.buttons() if b.text() == "Сохранить").click())
    monkeypatch.setattr(result_screen, "write_json_atomic", lambda *args: (_ for _ in ()).throw(PermissionError("read-only")))
    warnings = _warnings(monkeypatch)
    assert not screen.load(job)
    assert screen._save_button.isEnabled() and screen._speaker_fields["Speaker_00"].text() == "Иван"
    assert "read-only" in warnings[0]


@pytest.mark.parametrize("payload", [[], {"segments": "bad"}, {"segments": ["bad"]},
                                      {"segments": [{"start": None, "end": 1, "text": "text"}]}])
def test_corrupt_result_shows_readable_error(qapp, tmp_path, payload):
    job = _finished_job(tmp_path)
    _write(job / "merged" / "segments.json", payload)
    _write(job / "meta" / "run.json", {"input_path": [], "pipeline_config": "bad"})
    screen = result_screen.ResultScreen()
    assert screen.load(job)
    assert "Не удалось прочитать" in screen._transcript.toPlainText()
    assert screen._segments == []


def test_legacy_reversed_intervals_open_with_text_speaker_names_and_warning(qapp, tmp_path):
    job = _finished_job(tmp_path)
    path = job / "merged" / "segments.json"
    _write(path, {"segments": [
        {"start": 1059.334, "end": 1065.156, "speaker_id": "Speaker_00", "text": "Before"},
        {"start": 1065.176, "end": 1065.156, "speaker_id": "Speaker_00", "text": "Original text!"},
        {"start": 1071.698, "end": 1076.682, "speaker_id": "Speaker_01", "text": "After"},
    ]})
    _write(job / "speakers.json", {"Speaker_00": "Alice", "Speaker_01": "Bob"})
    before = path.read_bytes()

    screen = result_screen.ResultScreen()
    assert screen.load(job)

    rendered = screen._transcript.toPlainText()
    assert all(text in rendered for text in ("Before", "Original text!", "After", "Alice", "Bob"))
    assert "Не удалось прочитать" not in rendered
    assert "временные метки могут быть неточными" in screen._status_label.text()
    assert len(screen._segments) == 3
    assert screen._segments[1]["end"] == 1065.176
    assert not screen._save_button.isEnabled()
    assert path.read_bytes() == before


def test_history_reports_filesystem_and_plan_errors(qapp, isolated, tmp_path, monkeypatch):
    out = tmp_path / "out"
    job = _complete_job(out)
    _record_source(job, tmp_path / "call.wav")
    isolated().setValue(settings_keys.OUT_DIR, str(out))
    screen = history_screen.HistoryScreen()
    _write(job / "meta" / "run.json", {"input_path": "call.wav", "pipeline_config": []})
    warnings = _warnings(monkeypatch)
    screen._restart(screen._jobs[0], "export")
    assert "pipeline_config" in warnings[0]
    monkeypatch.setattr(history_screen, "scan_jobs", lambda *args: (_ for _ in ()).throw(PermissionError("denied")))
    screen.refresh()
    assert "denied" in screen._summary_label.text()


def test_result_reports_corrupt_names_without_overwriting_them(qapp, tmp_path):
    job = _finished_job(tmp_path)
    _write(job / "speakers.json", {"Speaker_00": 42})
    before = (job / "speakers.json").read_bytes()
    screen = result_screen.ResultScreen()
    assert screen.load(job)
    assert "Не удалось прочитать настройки" in screen._status_label.text()
    assert (job / "speakers.json").read_bytes() == before


def test_closing_window_can_cancel_unsaved_names(qapp, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PySide6.QtGui import QCloseEvent
    from diarrhizer_gui.main_window import MainWindow

    screen = result_screen.ResultScreen()
    screen.load(_finished_job(tmp_path))
    screen._speaker_fields["Speaker_00"].setText("Иван")
    monkeypatch.setattr(QMessageBox, "exec", lambda box: next(b for b in box.buttons() if b.text() == "Отмена").click())
    event = QCloseEvent()
    MainWindow.closeEvent(SimpleNamespace(_result=screen), event)
    assert not event.isAccepted()


def test_job_directory_failure_is_reported_as_failed_item(qapp, monkeypatch):
    from types import SimpleNamespace
    from diarrhizer_gui.main_window import MainWindow
    from diarrhizer_gui.job_queue import FAILED

    queue = JobQueue()
    queue.add([_run("new")])
    errors = []
    def fail(item):
        raise PermissionError("cannot allocate")
    host = SimpleNamespace(_queue=queue, _allocate_job=fail, _end_item=lambda *args: errors.append(args))
    MainWindow._start_next(host)
    assert errors == [(FAILED, "Не удалось создать задание: cannot allocate")]
