"""Result screen: the transcript of one job, speaker naming, playback.

- The transcript is shown as speaker turns (EXPORT:SPEAKER_TURNS), one
  colour per speaker; every timestamp is a link that plays the recording
  from that moment, and "▶" next to a speaker plays a sample of their voice -
  which is what makes "who is Speaker_01?" answerable.
- Names are saved to speakers.json and the exports are re-rendered right
  here, in-process: export is pure Python and takes milliseconds, so there
  is no need to go through the job queue for it.
- "Пересчитать спикеров" re-runs diarization with another speaker range
  (and adds speakers to a recognition-only job) through the job queue,
  keeping the transcript (GUI:JOB_PLANS).

Only PySide6 + light diarrhizer modules at import time; QtMultimedia is
imported on first use and the player simply stays hidden without it.
"""

import html
import json
import os
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTextBrowser,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from diarrhizer.artifacts import job_write_lock
from diarrhizer.audio_formats import find_job_audio
from diarrhizer.export.plain_transcript import format_plain_transcript
from diarrhizer.export.speakers import normalize_speaker_id
from diarrhizer.export.turns import (
    format_timestamp,
    format_turn_line,
    group_turns,
    speaking_time,
)
from diarrhizer.pipeline.settings import read_job_settings, read_object
from diarrhizer.pipeline.voice_refinement import (
    read_refined_voice_suggestions,
    read_voice_reviews,
)
from diarrhizer.pipeline.voice_review import confirm_voice_review, pending_voice_reviews
from diarrhizer.projects import (
    change_participant,
    export_path,
    participants,
    resolve_input,
)
from diarrhizer.transcript import (
    exports_current,
    load_transcript,
    resolve_conflict,
    save_revision,
)
from diarrhizer.transcript import speaker_id as segment_speaker
from diarrhizer.utils import write_json_atomic
from diarrhizer.voice_profiles import (
    read_voice_profiles,
    save_voice_sample,
    suggest_voice_names,
    voice_job_revision,
    voice_profile_scope,
)
from diarrhizer_gui.child_process import ChildProcess
from diarrhizer_gui.child_tasks import run_voice_task
from diarrhizer_gui.job_queue import QueuedRun
from diarrhizer_gui.job_scan import rediarize_plan
from diarrhizer_gui.screens.chat_dialog import ChatDialog
from diarrhizer_gui.screens.new_job_screen import hf_token_present
from diarrhizer_gui.screens.summary_dialog import SummaryDialog
from diarrhizer_gui.screens.transcript_editor import TranscriptEditor
from diarrhizer_gui.screens.voice_review_dialog import VoiceReviewDialog

SPEAKER_COLORS = [
    "#a85520", "#2c6fbb", "#2f7d52", "#8e44ad", "#c0392b", "#16808a", "#7a6a1f", "#d35400",
]
SAMPLE_SECONDS = 8.0
MAX_SEARCH_MATCHES = 5000

# (menu label, path relative to the job folder)
OPEN_TARGETS = [
    ("Протокол (result.md)", "export/result.md"),
    ("Текст (result.txt)", "export/result.txt"),
    ("Субтитры (result.srt)", "export/result.srt"),
    ("Данные (result.json)", "export/result.json"),
    ("Текст без спикеров (asr/transcript.txt)", "asr/transcript.txt"),
]


def unique_speakers(segments: list) -> list:
    """Unique normalized speaker_ids in order of first appearance."""
    seen = []
    for seg in segments:
        sid = normalize_speaker_id(seg.get("speaker_id") or "Speaker_00")
        if sid not in seen:
            seen.append(sid)
    return seen


def speaker_colors(turns: list) -> dict:
    """Display name -> colour, in order of first appearance."""
    colors: dict = {}
    for turn in turns:
        name = turn["speaker_name"]
        if name not in colors:
            colors[name] = SPEAKER_COLORS[len(colors) % len(SPEAKER_COLORS)]
    return colors


def build_transcript_html(segments: list, names: dict) -> str:
    """Speaker turns as HTML; each timestamp links to "t:<seconds>"."""
    if not segments:
        return "<p>Нет сегментов.</p>"
    turns = group_turns(segments, names)
    colors = speaker_colors(turns)
    parts = []
    for turn in turns:
        start = turn["start"]
        name = html.escape(turn["speaker_name"])
        text = html.escape(turn["text"])
        parts.append(
            f'<p style="margin:0 0 8px 0;">'
            f'<a href="t:{start:.3f}" style="color:#7d8394; text-decoration:none;">'
            f"[{format_timestamp(start)}]</a> "
            f'<b style="color:{colors[turn["speaker_name"]]};">{name}:</b> {text}</p>'
        )
    return "".join(parts)


def transcript_plain_text(segments: list, names: dict) -> str:
    """The transcript as result.txt shows it, for the clipboard."""
    return "\n\n".join(format_turn_line(turn) for turn in group_turns(segments, names)) + "\n"


def sample_range(segments: list, speaker_id: str) -> Optional[tuple]:
    """(start, end) of a speaker's longest segment, capped at SAMPLE_SECONDS."""
    best = None
    for seg in segments:
        if normalize_speaker_id(seg.get("speaker_id") or "Speaker_00") != speaker_id:
            continue
        start = float(seg.get("start") or 0.0)
        end = float(seg.get("end") or start)
        if best is None or end - start > best[1] - best[0]:
            best = (start, end)
    if best is None:
        return None
    return best[0], min(best[1], best[0] + SAMPLE_SECONDS)


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return {}
    return data if isinstance(data, dict) else {}


# [SEMANTIC-BEGIN] GUI:REEXPORT
# @purpose: Re-render the active transcript, optionally replacing speaker names, in the GUI process
# @description: Runs run_pipeline() with only ExportStage (pure Python, no torch) and force_stage="export",
#   restoring the shared recorded configuration and explicitly replacing names (an empty map clears them).
#   Takes milliseconds, so the Result screen calls it directly instead of queueing a job.
# @inputs: job_dir, speakers mapping {Speaker_XX: name}
# @outputs: run_pipeline() result dict; export/result.* rewritten
# @sideEffects: Writes export files
# @errors: FileNotFoundError (no merged/segments.json or no recorded input), RuntimeError, ValueError
# @see: STAGE:EXPORT, PIPELINE:RUNNER
def reexport(job_dir: Path, speakers: dict | None = None) -> dict:
    from diarrhizer.pipeline.runner import run_pipeline
    from diarrhizer.pipeline.stages.export import ExportStage

    return run_pipeline(
        out_dir=job_dir.parent,
        job_dir=job_dir,
        stages=[ExportStage()],
        force_stage="export",
        **({"speakers": speakers} if speakers is not None else {}),
    )
# [SEMANTIC-END] GUI:REEXPORT


# [SEMANTIC-BEGIN] GUI:REDIARIZE_DIALOG
# @purpose: Choose the number of voices for recalculating speaker assignments
# @description: For channel-separated jobs the range counts only remote voices and the local ID stays reserved.
# @inputs: recorded separation status, current remote/all speaker count, others_only flag
# @outputs: accepted minimum and maximum speaker counts
# @sideEffects: Shows a Qt dialog; no artifact writes
# @errors: Invalid ranges keep the dialog open
# @see: GUI:RESULT_SCREEN, GUI:JOB_PLANS, STAGE:DIARIZE
class RediarizeDialog(QDialog):
    def __init__(self, parent, has_diarization: bool, current_count: int, *, others_only: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle("Пересчитать спикеров" if has_diarization else "Разделить по спикерам")
        intro = QLabel(
            "Распознанный текст сохранится — заново выполнятся только диаризация, объединение и "
            "экспорт (обычно это несколько минут).\n\n"
            + (
                "Имена спикеров будут сброшены: новая диаризация нумерует спикеров заново "
                "(прежние имена сохранятся в speakers.before-rediarize.json)."
                if has_diarization
                else "Задание выполнялось в режиме «Только распознавание» — теперь реплики "
                "будут разделены по спикерам."
            )
        )
        intro.setWordWrap(True)
        if others_only:
            intro.setText("Заново разделить голоса только в канале собеседников. Ваш голос определяется "
                          "по своему каналу. Распознанный текст сохранится; имена будут сброшены "
                          "с резервной копией в speakers.before-rediarize.json.")
        self.min_spin = QSpinBox()
        self.min_spin.setRange(1, 20)
        self.max_spin = QSpinBox()
        self.max_spin.setRange(1, 20)
        count = max(1, current_count) if has_diarization else 2
        self.min_spin.setValue(count)
        self.max_spin.setValue(count)
        row = QHBoxLayout()
        row.addWidget(self.min_spin)
        row.addWidget(QLabel("–"))
        row.addWidget(self.max_spin)
        row.addStretch(1)
        hint = QLabel("Если число участников известно точно, укажите его в обоих полях.")
        hint.setStyleSheet("color: #7d8394;")

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Запустить")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)

        form = QFormLayout()
        form.addRow("Остальные (мин–макс):" if others_only else "Спикеры (мин–макс):", row)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addWidget(hint)
        layout.addWidget(buttons)

    def _accept(self) -> None:
        if self.min_spin.value() > self.max_spin.value():
            QMessageBox.warning(self, self.windowTitle(), "Минимум не может быть больше максимума.")
            return
        self.accept()
# [SEMANTIC-END] GUI:REDIARIZE_DIALOG


# [SEMANTIC-BEGIN] GUI:RESULT_SCREEN
# @purpose: Display and edit the active transcript, its speaker assignments and global names.
# @description: Draft edits share the existing player. Save writes the manual snapshot under the job
#   lock and reports success only after every exporter completes. Navigation settles dirty edits.
#   Conflicts require selecting a whole version. Failed exports can be retried after reopening.
#   Display built-in and saved names only for speakers with turns in this result.
#   When the job omits its playback mix, the combined player is disabled; voice files remain separate.
#   An unopened result has no dirty state; saves hold the per-job OS write lock through re-export.
#   Team-scoped suggestions are explicit roster entries; typing/saving a speaker alone never enrolls a name.
#   Voice enrollment is explicit. A child selects continuous solo speech from saved audio. Suggested names
#   only fill the draft on acceptance, and the standard name save updates the job and exports.
#   A fresh merged result offers names found during profile-assisted diarization in the same editor.
#   Interval hints have a separate listening dialog. Confirming one changes only its aligned words
#   in the manual revision. Recheck the team, transcript and names under the job lock before saving.
#   Label-wide proposals remain available only for speakers with unchanged source turns.
#   Voice results are discarded when the result, its source artifacts, or its team changes.
#   Moving a job refreshes suggestions from its new team while preserving unsaved job-specific names.
#   Me-others results label model-free separation and offer recalculation only for the remote channel.
#   Track-separated jobs display the actual selected audio-track numbers rather than internal L/R slots.
#   Invalid transcript JSON is shown as a readable error. Failed writes keep edits available to retry.
#   Legacy reversed intervals are recovered in memory by READ:MERGED_SEGMENTS; alignment warnings
#   remain visible while all transcript text and speaker names are available without recomputation.
#   Diarization requests only enqueue work; the runner backs up names when the stage actually starts.
# @inputs: job artifacts and user edits
# @outputs: rendered transcript, saved mapping and exports, queued run requests
# @sideEffects: Reads job files; explicit actions save names, a manual revision or team voice profiles.
#   Opens the shared participant manager at the current playhead or a named profile, preserving drafts.
#   Optional call-wide regrouping previews aligned word changes and checks job and profile
#   snapshots again under lock before writing a manual revision and refreshed exports.
# @errors: Disk/schema failures are reported in the screen or a dialog
# @see: CONFIG:RESUME, GUI:REEXPORT, GUI:JOB_PLANS, VOICE:PROFILES, DIARIZE:VOICE_SUGGESTIONS, GUI:VOICE_REVIEW
class ResultScreen(QWidget):
    back_requested = Signal()
    runs_requested = Signal(list)  # [QueuedRun]

    def __init__(self) -> None:
        super().__init__()
        self._job_dir: Optional[Path] = None
        self._segments: list = []
        self._version = None
        self._export_pending = False
        self._names: dict = {}
        self._meta: dict = {}
        self._speaker_fields: dict = {}
        self._has_diarization = False
        self._voice_worker: Optional[ChildProcess] = None
        self._voice_matches: dict = {}
        self._voice_match_buttons: dict = {}
        self._voice_match_revision: tuple | None = None
        self._voice_reviews = []
        self._matches: list = []
        self._match_index = -1

        # player state (QtMultimedia is created lazily, see _ensure_player)
        self._player = None
        self._audio_output = None
        self._stop_at_ms: Optional[int] = None
        self._slider_dragging = False

        # --- header ---
        self._title_label = QLabel("Просмотр результата")
        self._title_label.setStyleSheet("font-size: 18px; font-weight: 600;")
        self._title_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._subtitle_label = QLabel()
        self._subtitle_label.setStyleSheet("color: #7d8394;")

        self._open_menu = QMenu(self)
        open_button = QToolButton()
        open_button.setText("Открыть файл")
        open_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        open_button.setMenu(self._open_menu)
        self._open_menu.aboutToShow.connect(self._fill_open_menu)

        folder_button = QPushButton("Папка задания")
        folder_button.clicked.connect(self._open_folder)

        self._summary_button = QPushButton("Саммаризация…")
        self._summary_button.setToolTip(
            "Краткое изложение разговора языковой моделью по сохранённому протоколу: "
            "выбор шаблона промпта и провайдера"
        )
        self._summary_button.clicked.connect(self._open_summary)
        self._chat_button = QPushButton("Диалог с моделью…")
        self._chat_button.setToolTip(
            "Задать языковой модели несколько вопросов о разговоре: протокол — её контекст, диалоги сохраняются в "
            "папке задания"
        )
        self._chat_button.clicked.connect(self._open_chat)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title_box.addWidget(self._title_label)
        title_box.addWidget(self._subtitle_label)
        header.addLayout(title_box, stretch=1)
        header.addWidget(self._summary_button)
        header.addWidget(self._chat_button)
        header.addWidget(open_button)
        header.addWidget(folder_button)

        # --- speakers ---
        speakers_title = QLabel("Спикеры")
        self._members_button = QPushButton("Участники и голоса…")
        self._members_button.setToolTip("Образцы голосов, сравнение на шкале времени и перенос участников")
        self._members_button.clicked.connect(lambda: self._manage_members())
        self._recheck_button = QPushButton("Перепроверить спикеров…")
        self._recheck_button.setToolTip("Разделить смешанные реплики и объединить дубли по голосовым профилям")
        self._recheck_button.clicked.connect(self._recheck_speakers)
        speakers_title.setStyleSheet("font-weight: 600; padding-top: 6px;")
        self._speakers_grid = QGridLayout()
        self._speakers_grid.setHorizontalSpacing(8)
        self._speakers_grid.setVerticalSpacing(4)
        speakers_widget = QWidget()
        speakers_widget.setLayout(self._speakers_grid)
        self._speakers_scroll = QScrollArea()
        self._speakers_scroll.setWidgetResizable(True)
        self._speakers_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._speakers_scroll.setWidget(speakers_widget)
        self._speakers_scroll.setMaximumHeight(170)

        self._speakers_hint = QLabel(
            "▶ — послушать фрагмент речи спикера. Одинаковое имя у двух спикеров объединяет их реплики "
            "(диаризация иногда делит одного человека надвое)."
        )
        self._speakers_hint.setWordWrap(True)
        self._speakers_hint.setStyleSheet("color: #7d8394;")

        self._save_button = QPushButton("Сохранить имена")
        self._save_button.setEnabled(False)
        self._save_button.setToolTip("Сохранить имена и сразу обновить экспорт в MD/TXT/SRT/JSON")
        self._save_button.clicked.connect(self._save_names)
        self._rediarize_button = QPushButton("Пересчитать спикеров…")
        self._rediarize_button.clicked.connect(self._rediarize)
        self._voice_button = QPushButton("Предложить имена")
        self._voice_button.setToolTip("Сравнить голоса с профилями этой команды. Профиль можно сохранить через «Имена ▾».")
        self._voice_button.setEnabled(False)
        self._voice_button.clicked.connect(self._voice_action)
        self._review_button = QPushButton()
        self._review_button.hide()
        self._review_button.setToolTip("Прослушать сомнительные совпадения. Каждую реплику нужно подтвердить отдельно.")
        self._review_button.clicked.connect(self._review_voice)
        self._status_label = QLabel()
        self._status_label.setWordWrap(True)
        actions_row = QHBoxLayout()
        actions_row.addWidget(self._save_button)
        actions_row.addWidget(self._rediarize_button)
        actions_row.addWidget(self._voice_button)
        actions_row.addWidget(self._review_button)
        actions_row.addWidget(self._status_label, stretch=1)

        # --- search / copy ---
        self._search_field = QLineEdit()
        self._search_field.setPlaceholderText("Поиск по тексту (Ctrl+F)…")
        self._search_field.setClearButtonEnabled(True)
        self._search_field.returnPressed.connect(lambda: self._step_match(1))
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(200)
        self._search_timer.timeout.connect(self._update_search)
        self._search_field.textChanged.connect(self._search_timer.start)
        prev_button = QPushButton("▲")
        prev_button.setFixedWidth(32)
        prev_button.setToolTip("Предыдущее совпадение")
        prev_button.clicked.connect(lambda: self._step_match(-1))
        next_button = QPushButton("▼")
        next_button.setFixedWidth(32)
        next_button.setToolTip("Следующее совпадение (Enter)")
        next_button.clicked.connect(lambda: self._step_match(1))
        self._match_label = QLabel()
        self._match_label.setStyleSheet("color: #7d8394;")
        copy_button = QPushButton("Копировать текст")
        copy_button.setToolTip("Весь протокол с текущими именами — в буфер обмена")
        copy_button.clicked.connect(self._copy_transcript)
        search_row = QHBoxLayout()
        search_row.addWidget(self._search_field, stretch=1)
        search_row.addWidget(prev_button)
        search_row.addWidget(next_button)
        search_row.addWidget(self._match_label)
        search_row.addSpacing(12)
        search_row.addWidget(copy_button)
        self._search_bar = QWidget()
        self._search_bar.setLayout(search_row)
        QShortcut(QKeySequence.StandardKey.Find, self, self._focus_search)

        # --- transcript ---
        self._transcript = QTextBrowser()
        self._transcript.setOpenLinks(False)
        self._transcript.setOpenExternalLinks(False)
        self._transcript.anchorClicked.connect(self._on_anchor)
        self._transcript.setStyleSheet("QTextBrowser { font-size: 13px; padding: 6px; }")
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(250)
        self._render_timer.timeout.connect(self._render_transcript)
        self._edit_button = QPushButton("Редактировать транскрипцию")
        self._edit_button.clicked.connect(self._start_edit)
        self._edit_button.setEnabled(False)
        actions_row.insertWidget(2, self._edit_button)
        self._retry_button = QPushButton("Обновить экспорты")
        self._retry_button.clicked.connect(self._retry_export)
        self._retry_button.hide()
        actions_row.insertWidget(3, self._retry_button)
        self._editor = TranscriptEditor()
        self._editor.save_requested.connect(self._save_edits)
        self._editor.cancel_requested.connect(self._cancel_edits)
        self._editor.play_requested.connect(self._play_from)
        self._editor.hide()
        self._view_controls = (speakers_title, self._members_button, self._recheck_button,
                               self._speakers_scroll, self._speakers_hint,
                               self._save_button, self._rediarize_button, self._voice_button, self._edit_button,
                               self._search_bar, self._transcript)

        # --- player ---
        self._play_button = QPushButton("▶")
        self._play_button.setFixedWidth(36)
        self._play_button.setToolTip("Воспроизвести / пауза. Щелчок по времени в тексте — перейти к реплике")
        self._play_button.clicked.connect(self._toggle_play)
        self._position_label = QLabel("00:00:00 / 00:00:00")
        self._position_label.setStyleSheet("color: #565c6b; font-family: Consolas;")
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.sliderPressed.connect(self._on_slider_pressed)
        self._slider.sliderReleased.connect(self._on_slider_released)
        self._player_bar = QWidget()
        player_row = QHBoxLayout(self._player_bar)
        player_row.setContentsMargins(0, 0, 0, 0)
        player_row.addWidget(self._play_button)
        player_row.addWidget(self._position_label)
        player_row.addWidget(self._slider, stretch=1)
        self._player_bar.hide()
        self._player_note = QLabel()
        self._player_note.setStyleSheet("color: #7d8394;")
        self._player_note.hide()

        back_button = QPushButton("Назад к истории")
        back_button.clicked.connect(self.back_requested)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.addLayout(header)
        speakers_header = QHBoxLayout()
        speakers_header.addWidget(speakers_title, 1)
        speakers_header.addWidget(self._recheck_button)
        speakers_header.addWidget(self._members_button)
        layout.addLayout(speakers_header)
        layout.addWidget(self._speakers_scroll)
        layout.addWidget(self._speakers_hint)
        layout.addLayout(actions_row)
        layout.addWidget(self._search_bar)
        layout.addWidget(self._transcript, stretch=1)
        layout.addWidget(self._editor, stretch=1)
        layout.addWidget(self._player_bar)
        layout.addWidget(self._player_note)
        layout.addWidget(back_button, alignment=Qt.AlignmentFlag.AlignRight)

    # --- loading ---------------------------------------------------------------

    def load(self, job_dir: Path) -> bool:
        if self._job_dir is not None and not self._names_settled("открытие результата"):
            return False
        self._load_job(job_dir)
        return True

    def _load_job(self, job_dir: Path) -> None:
        self._cancel_voice_work()
        self._voice_reviews.clear()
        self._voice_matches.clear()
        self._voice_match_revision = None
        self._render_timer.stop()
        self._set_editing(False)
        self._job_dir = job_dir
        self._set_status("", "#565c6b")

        read_error = None
        self._version = None
        self._export_pending = False
        try:
            self._version = load_transcript(job_dir)
            self._segments = [] if self._version.conflict else self._version.segments
            self._export_pending = not self._version.conflict and not exports_current(job_dir, self._version)
        except (OSError, ValueError, UnicodeError) as exc:
            self._segments = []
            read_error = str(exc)

        self._names = {}
        self._job_names = {}
        self._meta = {}
        try:
            self._meta = read_object(job_dir / "meta" / "run.json")
            names = read_job_settings(job_dir, self._meta)["speakers"]
            self._job_names = names
            self._names = {sid: names[sid] for sid in unique_speakers(self._segments) if sid in names}
        except (OSError, ValueError, UnicodeError) as exc:
            self._set_status(f"Не удалось прочитать настройки задания: {exc}", "#c0392b")
        if not isinstance(self._meta.get("input_path"), str):
            self._meta.pop("input_path", None)
        self._has_diarization = (job_dir / "diar" / "diarization.json").exists()
        input_path = self._meta.get("input_path")
        self._title_label.setText(job_dir.name if (job_dir / "job.json").is_file() else Path(input_path).name if input_path else job_dir.name)
        self._subtitle_label.setText(self._subtitle())
        self._rediarize_button.setText(
            "Пересчитать спикеров…" if self._has_diarization else "Разделить по спикерам…"
        )
        self._rediarize_button.setToolTip(
            "Заново разделить спикеров с учётом голосовых профилей команды по готовому распознаванию"
            if self._has_diarization
            else "Добавить разделение по спикерам с учётом голосовых профилей команды"
        )
        self._rediarize_button.setEnabled((job_dir / "asr" / "transcript.json").exists())
        conflict = self._version is not None and self._version.conflict
        self._edit_button.setText("Выбрать версию транскрипции…" if conflict else "Редактировать транскрипцию")
        self._edit_button.setEnabled(conflict or bool(self._segments))
        self._retry_button.setVisible(self._export_pending)
        self._summary_button.setEnabled(not conflict and not self._export_pending and export_path(job_dir, "md").exists())
        self._chat_button.setEnabled(self._summary_button.isEnabled())

        self._rebuild_speaker_panel()
        self._load_refined_voice_matches()
        self._load_voice_reviews()
        self._render_transcript()
        self._update_save_state()
        self._load_audio()

        if read_error:
            self._transcript.setPlainText(f"Не удалось прочитать транскрипцию: {read_error}")
        elif conflict:
            self._transcript.setPlainText(
                "После повторной обработки исходные реплики изменились. Сохранены обе версии. "
                "Нажмите «Выбрать версию транскрипции…», чтобы продолжить работу и обновить экспорты."
            )
        elif self._export_pending:
            self._set_status("Экспорты требуют обновления.", "#a66a00")
        elif not self._status_label.text():
            warnings = sum(bool(seg.get("alignment_warning")) for seg in self._segments)
            if warnings:
                self._set_status(
                    f"Предупреждения о выравнивании в сегментах: {warnings}. "
                    "Текст сохранён; временные метки могут быть неточными.", "#a66a00",
                )

    def _subtitle(self) -> str:
        config = self._meta.get("pipeline_config") or {}
        if not isinstance(config, dict):
            config = {}
        parts = []
        if self._version is not None and self._version.manual is not None and not self._version.conflict:
            parts.append("ручная редакция")
        name = self._job_dir.name if self._job_dir else ""
        if self._segments:
            duration = max(float(seg.get("end") or 0) for seg in self._segments)
            parts.append(f"длительность {format_timestamp(duration)}")
        if config.get("language"):
            parts.append(f"язык {config['language']}")
        if config.get("asr_model"):
            parts.append(f"модель {config['asr_model']}")
        if config.get("channel_mode") == "me-others":
            channel = "L" if config.get("my_channel", "left") == "left" else "R"
            if config.get("channel_source") == "tracks":
                parts.append(f"Я / остальные · дорожки {config.get('my_track', 1)} / {config.get('others_track', 2)}")
            else:
                parts.append(f"Я / остальные · мой канал {channel}")
            if config.get("one_on_one"):
                parts.append("один на один, без диаризации")
        if self._has_diarization:
            parts.append(f"спикеров {len(unique_speakers(self._segments))}")
        else:
            parts.append("без разделения по спикерам")
        return " · ".join([name] + parts)

    def _rebuild_speaker_panel(self) -> None:
        while self._speakers_grid.count():
            item = self._speakers_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._speaker_fields = {}
        self._roster_buttons = {}
        self._voice_match_buttons = {}
        self._roster_dir = voice_profile_scope(self._job_dir)
        try:
            known = participants(self._roster_dir)
        except (OSError, ValueError) as exc:
            known = []
            self._set_status(str(exc), "#b23b35")

        totals = speaking_time(self._segments)
        total = sum(totals.values()) or 1.0
        for row, speaker_id in enumerate(unique_speakers(self._segments)):
            play = QPushButton("▶")
            play.setFixedWidth(32)
            play.setToolTip("Послушать фрагмент речи этого спикера")
            play.clicked.connect(lambda checked=False, sid=speaker_id: self._play_sample(sid))
            play.setEnabled(False)  # _load_audio() enables it once a source is loaded

            id_label = QLabel(speaker_id)
            id_label.setMinimumWidth(90)

            field = QLineEdit(self._names.get(speaker_id, ""))
            field.setPlaceholderText(f"имя для {speaker_id}")
            field.textChanged.connect(self._on_names_edited)
            self._speaker_fields[speaker_id] = field
            self._set_completer(field, known)
            names = QPushButton("Имена ▾")
            menu = QMenu(names)
            names.setMenu(menu)
            menu.aboutToShow.connect(lambda m=menu, f=field: self._roster_menu(m, f))
            match = QPushButton()
            match.setMaximumWidth(185)
            match.clicked.connect(lambda checked=False, sid=speaker_id: self._accept_voice_name(sid))
            match.hide()
            self._voice_match_buttons[speaker_id] = match
            add = QPushButton("Добавить в команду")
            add.setToolTip("Сохранить имя для следующих созвонов этой команды; само назначение имени этого не делает")
            add.setEnabled(bool(field.text().strip()) and field.text().strip() not in known)
            add.clicked.connect(lambda checked=False, f=field: self._change_roster(f.text().strip()))
            field.textChanged.connect(lambda text, b=add: b.setEnabled(bool(text.strip()) and text.strip() not in self._known_names()))
            self._roster_buttons[speaker_id] = add

            seconds = totals.get(speaker_id, 0.0)
            stats = QLabel(f"{format_timestamp(seconds)} · {seconds / total:.0%}")
            stats.setStyleSheet("color: #7d8394;")
            stats.setToolTip("Сколько времени говорит спикер и его доля в разговоре")

            self._speakers_grid.addWidget(play, row, 0)
            self._speakers_grid.addWidget(id_label, row, 1)
            self._speakers_grid.addWidget(field, row, 2)
            self._speakers_grid.addWidget(stats, row, 3)
            self._speakers_grid.addWidget(names, row, 4)
            self._speakers_grid.addWidget(add, row, 5)
            self._speakers_grid.addWidget(match, row, 6)
        self._speakers_grid.setColumnStretch(2, 1)
        self._update_voice_controls()

    @staticmethod
    def _set_completer(field, known):
        completer = QCompleter(known, field)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        field.setCompleter(completer)

    def _known_names(self):
        try:
            return participants(self._roster_dir)
        except (OSError, ValueError):
            return []

    def _roster_menu(self, menu, field):
        menu.clear()
        known = self._known_names()
        for name in known:
            menu.addAction(name, lambda checked=False, n=name: field.setText(n))
        if not known:
            menu.addAction("Сохранённых имён пока нет").setEnabled(False)
        if self._has_diarization:
            speaker = next(sid for sid, candidate in self._speaker_fields.items() if candidate is field)
            menu.addSeparator()
            enroll = menu.addAction(
                "Сохранить голос в профиль",
                lambda checked=False: self._start_voice_work((speaker, field.text().strip())),
            )
            enroll.setEnabled(bool(field.text().strip()) and self._voice_worker is None)
        name = field.text().strip()
        if name in known:
            inspect = menu.addAction("Открыть профиль участника…", lambda checked=False, n=name: self._manage_members(n))
            inspect.setEnabled(self._voice_worker is None)
        remove = menu.addMenu("Удалить имя из команды")
        for name in known:
            remove.addAction(name, lambda checked=False, n=name: self._change_roster(n, remove=True))
        remove.setEnabled(bool(known))

    def _change_roster(self, name, remove=False):
        try:
            if remove and name in read_voice_profiles(self._roster_dir):
                reply = QMessageBox.question(self, "Удаление участника",
                                             f"Удалить из команды имя «{name}» и его голосовой профиль?")
                if reply != QMessageBox.StandardButton.Yes:
                    return
            change_participant(self._roster_dir, name, remove=remove)
        except (OSError, ValueError, RuntimeError) as exc:
            self._set_status(str(exc), "#b23b35")
            return
        self.refresh_team()

    def refresh_team(self):
        """Refresh destination-team suggestions after a job move without rebuilding its editor."""
        if self._job_dir is None:
            return
        self._cancel_voice_work()
        self._voice_matches.clear()
        self._voice_match_revision = None
        self._update_voice_controls()
        self._roster_dir = voice_profile_scope(self._job_dir)
        self._load_voice_reviews()
        identity = read_object(self._job_dir / "job.json")
        if identity:
            self._title_label.setText(identity["title"])
            self._meta = read_object(self._job_dir / "meta" / "run.json")
            self._subtitle_label.setText(self._subtitle())
        known = self._known_names()
        for sid, field in self._speaker_fields.items():
            self._set_completer(field, known)
            self._roster_buttons[sid].setEnabled(bool(field.text().strip()) and field.text().strip() not in known)

    def _load_refined_voice_matches(self) -> None:
        if not self._speaker_fields or self._version is None:
            return
        try:
            revision = voice_job_revision(self._job_dir)
            matches = read_refined_voice_suggestions(self._job_dir)
            if voice_job_revision(self._job_dir) != revision:
                return
        except (OSError, ValueError, OverflowError):
            return
        if self._version.manual is not None:
            matches = {sid: match for sid, match in matches.items()
                       if [s for s in self._version.source if segment_speaker(s) == sid]
                       == [s for s in self._segments if segment_speaker(s) == sid]}
        self._voice_matches = {speaker: match for speaker, match in matches.items()
                               if speaker in self._speaker_fields and speaker not in self._names}
        self._voice_match_revision = revision
        self._update_voice_controls()

    def _load_voice_reviews(self) -> None:
        self._voice_reviews = []
        if self._version and self._segments:
            try:
                hints = [h for h in read_voice_reviews(self._job_dir) if self._names.get(h["speaker"]) != h["name"]]
                self._voice_reviews = pending_voice_reviews(self._version, hints)
            except (OSError, ValueError, OverflowError):
                pass
        self._review_button.setText(f"Проверить реплики ({len(self._voice_reviews)})")
        self._review_button.setVisible(bool(self._voice_reviews) and self._editor.isHidden())

    def _review_voice(self) -> None:
        if not self._names_settled("проверка реплик"):
            return
        self._load_voice_reviews()
        if not self._voice_reviews:
            self._set_status("Подсказки больше не актуальны. Пересчитайте спикеров.", "#a66a00")
            return
        job = self._job_dir
        dialog = VoiceReviewDialog(self, self._voice_reviews, not self._player_bar.isHidden())
        dialog.play_requested.connect(self._play_from)
        if dialog.exec() != QDialog.DialogCode.Accepted or job != self._job_dir:
            return
        review = dialog.current
        if dialog.edit_requested:
            self._start_edit()
            if not self._editor.isHidden() and review.row is not None:
                self._editor.table.setCurrentCell(review.row, 3)
            return
        saved = False
        try:
            with job_write_lock(job):
                if (load_transcript(job) != self._version or read_job_settings(job)["speakers"] != self._job_names
                        or review.hint not in read_voice_reviews(job)):
                    raise ValueError("Задание или профили изменились. Откройте результат заново.")
                segments, names = confirm_voice_review(self._version, review, dialog.name.text(), self._job_names)
                save_revision(job, self._version, segments)
                saved = True
                reexport(job, names)
        except (OSError, ValueError, RuntimeError) as exc:
            if saved:
                self._load_job(job)
            message = f"Ручная версия сохранена. Проверьте имя и обновите экспорт.\n{exc}" if saved else str(exc)
            QMessageBox.warning(self, "Проверка реплики", message)
            return
        self._load_job(job)
        self._set_status("Реплика подтверждена. Ручная версия и экспорты обновлены.", "#2f7d52")

    def _recheck_speakers(self):
        from diarrhizer.pipeline.voice_recheck import apply_regrouping
        from diarrhizer.pipeline.voice_refinement import job_voice_references
        from diarrhizer.voice_recording import job_recordings
        from diarrhizer_gui.screens.voice_recheck_dialog import VoiceRecheckDialog

        if not self._names_settled("перепроверка спикеров"):
            return
        job, version = self._job_dir, self._version
        names = dict(self._job_names)
        saved = False
        try:
            references = job_voice_references(job)
            if not references:
                raise ValueError("Сначала добавьте голосовые профили в список участников этого звонка.")
            source = next((s for s in job_recordings(job) if s.diarized), None)
            if not source or not source.spans():
                raise ValueError("Нужны исходная дорожка и разметка диаризации. Режим один на один не поддерживается.")
            if not any((s.get("channel") or "") == source.channel for s in version.segments):
                raise ValueError("Канал диаризации не совпадает с разметкой реплик. Проверьте настройки дорожек.")
            revision = source.revision()
            dialog = VoiceRecheckDialog(self, version, names, source, references, not self._player_bar.isHidden())
            dialog.play_requested.connect(self._play_from)
            try:
                dialog.worker.start()
                if dialog.exec() != QDialog.DialogCode.Accepted:
                    return
                changes = dialog.approved()
            finally:
                if self._player:
                    self._player.pause()
                dialog.deleteLater()
            with job_write_lock(job), job_write_lock(self._roster_dir):
                if (job != self._job_dir or load_transcript(job) != version or source.revision() != revision
                        or read_job_settings(job)["speakers"] != names or references != job_voice_references(job)):
                    raise ValueError("Запись, имена или профили изменились. Откройте результат заново.")
                segments, updated = apply_regrouping(version, names, changes)
                save_revision(job, version, segments)
                saved = True
                reexport(job, updated)
        except (OSError, ValueError, RuntimeError) as exc:
            if saved:
                self._load_job(job)
            prefix = "Ручная версия сохранена. Проверьте имена и повторите экспорт. " if saved else ""
            QMessageBox.warning(self, "Перепроверка спикеров", prefix + str(exc))
            return
        self._load_job(job)
        self._set_status(f"Исправлено фрагментов — {len(changes)}. Экспорты обновлены.", "#2f7d52")

    def _manage_members(self, member=None):
        from diarrhizer_gui.screens.member_dialog import open_members

        if not self._job_dir:
            return
        position = 0.
        if self._player and not self._player_bar.isHidden():
            self._player.pause()
            position = self._player.position() / 1000
        if open_members(self, self._roster_dir, self._job_dir, position, member=member):
            self.refresh_team()

    def _update_voice_controls(self) -> None:
        running = self._voice_worker is not None
        self._members_button.setEnabled(not running)
        self._recheck_button.setEnabled(bool(not running and self._has_diarization and self._version
                                             and not self._version.conflict and self._segments))
        self._review_button.setEnabled(not running)
        self._voice_button.setText("Отменить анализ голосов" if running else "Предложить имена")
        self._voice_button.setEnabled(self._has_diarization and bool(self._speaker_fields))
        for speaker, button in self._voice_match_buttons.items():
            match = self._voice_matches.get(speaker)
            if match:
                name = match["name"]
                label = button.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, 135)
                button.setText("✓ " + label.replace("&", "&&"))
                button.setToolTip(f"Подставить «{name}». Сходство голосов {match['score']:.2f}.")
                button.setAccessibleName(f"Подставить имя {name} для {speaker}")
            button.setVisible(match is not None)

    def _voice_action(self) -> None:
        if self._voice_worker is not None:
            self._cancel_voice_work()
            self._set_status("Анализ голосов отменён.", "#565c6b")
        else:
            self._start_voice_work()

    def _cancel_voice_work(self) -> None:
        if self._voice_worker is not None:
            worker = self._voice_worker
            self._voice_worker = None
            worker.kill()
            self._update_voice_controls()

    def _start_voice_work(self, enrollment: tuple[str, str] | None = None) -> None:
        job = self._job_dir
        if job is None or not self._has_diarization or self._voice_worker is not None:
            return
        scope = self._roster_dir
        try:
            if enrollment is None and not read_voice_profiles(scope):
                self._set_status(
                    "В команде пока нет голосовых профилей. Введите имя спикера и выберите "
                    "«Сохранить голос в профиль» в меню «Имена».",
                    "#565c6b",
                )
                return
            revision = voice_job_revision(job)
        except (OSError, ValueError) as exc:
            self._set_status(str(exc), "#b23b35")
            return
        speakers = [enrollment[0]] if enrollment else list(self._speaker_fields)
        replies = []
        worker = ChildProcess(run_voice_task, (str(job), speakers), self)
        worker.message.connect(replies.append)
        worker.exited.connect(lambda code: self._voice_finished(worker, code, replies, job, scope, revision, enrollment))
        self._voice_worker = worker
        if enrollment is None:
            self._voice_matches.clear()
            self._voice_match_revision = None
        self._update_voice_controls()
        self._set_status("Анализируем голосовые образцы…", "#565c6b")
        try:
            worker.start()
        except (OSError, RuntimeError) as exc:
            self._voice_worker = None
            worker.deleteLater()
            self._update_voice_controls()
            self._set_status(f"Не удалось запустить анализ голоса: {exc}", "#b23b35")

    def _voice_finished(self, worker, code, replies, job, scope, revision, enrollment) -> None:
        worker.deleteLater()
        if self._voice_worker is not worker:
            return
        self._voice_worker = None
        self._update_voice_controls()
        if (job, scope) != (self._job_dir, self._roster_dir):
            return
        try:
            if revision != voice_job_revision(job):
                self._set_status("Задание изменилось. Откройте результат заново и повторите анализ.", "#a66a00")
                return
            if not replies or replies[-1][0] != "finished":
                error = replies[-1][2] if replies else f"Процесс анализа голоса завершился с кодом {code}."
                self._set_status(error, "#b23b35")
                return
            embeddings = replies[-1][1]
            if not embeddings:
                self._set_status("Не найдено трёх секунд непрерывной речи без наложения голосов. "
                                 "Попробуйте другой звонок.", "#a66a00")
                return
            if enrollment:
                speaker, name = enrollment
                with job_write_lock(job):
                    if revision != voice_job_revision(job):
                        raise ValueError("Задание изменилось. Откройте результат заново и повторите анализ.")
                    details = replies[-1][2] if len(replies[-1]) > 2 else {}
                    save_voice_sample(scope, job, speaker, name, embeddings[speaker], details=details.get(speaker))
                self.refresh_team()
                self._set_status(f"Голосовой профиль «{name}» сохранён.", "#2f7d52")
            else:
                self._voice_matches = suggest_voice_names(embeddings, read_voice_profiles(scope))
                self._voice_match_revision = revision
                self._update_voice_controls()
                self._set_status(
                    "Нажмите на предложенное имя рядом со спикером, затем проверьте и сохраните имена."
                    if self._voice_matches else "Уверенных совпадений с голосовыми профилями нет.",
                    "#565c6b",
                )
        except (OSError, ValueError, RuntimeError) as exc:
            self._set_status(str(exc), "#b23b35")

    def _accept_voice_name(self, speaker: str) -> None:
        match = self._voice_matches.get(speaker)
        if match is None or self._job_dir is None:
            return
        try:
            if self._voice_match_revision != voice_job_revision(self._job_dir):
                self._voice_matches.clear()
                self._update_voice_controls()
                self._set_status("Задание изменилось. Откройте результат заново и повторите анализ.", "#a66a00")
                return
        except OSError as exc:
            self._set_status(str(exc), "#b23b35")
            return
        self._voice_matches.pop(speaker)
        self._speaker_fields[speaker].setText(match["name"])
        self._update_voice_controls()
        self._set_status("Имя подставлено. Его можно исправить перед сохранением.", "#565c6b")

    def _current_names(self) -> dict:
        return {
            sid: field.text().strip()
            for sid, field in self._speaker_fields.items()
            if field.text().strip()
        }

    def _on_names_edited(self) -> None:
        self._render_timer.start()
        self._update_save_state()

    def _update_save_state(self) -> None:
        dirty = self._current_names() != self._names
        self._save_button.setEnabled(dirty and self._job_dir is not None)
        self._save_button.setText("Сохранить имена •" if dirty else "Сохранить имена")

    def _render_transcript(self) -> None:
        scroll = self._transcript.verticalScrollBar().value()
        self._transcript.setHtml(build_transcript_html(self._segments, self._current_names()))
        self._transcript.verticalScrollBar().setValue(scroll)
        if self._search_field.text():
            self._update_search(keep_position=True)

    # --- open / copy -------------------------------------------------------------

    def _fill_open_menu(self) -> None:
        self._open_menu.clear()
        if self._job_dir is None:
            return
        for label, rel_path in OPEN_TARGETS:
            path = export_path(self._job_dir, Path(rel_path).suffix) if rel_path.startswith("export/result.") else self._job_dir / rel_path
            if rel_path.startswith("export/result."):
                label = label.replace(Path(rel_path).name, path.name)
            action = self._open_menu.addAction(label)
            if rel_path == "asr/transcript.txt":
                action.setEnabled((self._job_dir / "asr" / "transcript.json").exists())
                action.triggered.connect(self._open_plain_text)
            else:
                action.setEnabled(path.exists() and not self._export_pending and self._version is not None
                                  and not self._version.conflict)
                action.triggered.connect(lambda checked=False, p=path: self._open_file(p))
        self._open_menu.addSeparator()
        audio = find_job_audio(self._job_dir)
        action = self._open_menu.addAction("Аудио задания")
        action.setEnabled(audio is not None)
        if audio is not None:
            action.triggered.connect(lambda checked=False, p=audio: self._open_file(p))
        original = resolve_input(self._job_dir, self._meta["input_path"]) if self._meta.get("input_path") else None
        action = self._open_menu.addAction("Исходный файл")
        action.setEnabled(original is not None and original.exists())
        if original is not None:
            action.triggered.connect(lambda checked=False, p=original: self._open_file(p))

    def _open_folder(self) -> None:
        if self._job_dir is not None:
            os.startfile(str(self._job_dir))

    def _open_plain_text(self) -> None:
        """Open asr/transcript.txt, building it from transcript.json first when
        the job predates that file (or it was deleted)."""
        if self._job_dir is None:
            return
        txt_path = self._job_dir / "asr" / "transcript.txt"
        if not txt_path.exists():
            data = _read_json(self._job_dir / "asr" / "transcript.json")
            try:
                txt_path.write_text(format_plain_transcript(data.get("segments", [])), encoding="utf-8")
            except OSError:
                return
        os.startfile(str(txt_path))

    def _open_file(self, path: Optional[Path]) -> None:
        if path is not None and path.exists():
            os.startfile(str(path))

    def _copy_transcript(self) -> None:
        if not self._segments:
            return
        QApplication.clipboard().setText(transcript_plain_text(self._segments, self._current_names()))
        self._set_status("Текст скопирован в буфер обмена.", "#2f7d52")

    # --- saving / re-running ---------------------------------------------------------

    def _set_editing(self, enabled: bool) -> None:
        if enabled:
            self._cancel_voice_work()
        for widget in self._view_controls:
            widget.setVisible(not enabled)
        self._editor.setVisible(enabled)
        self._review_button.setVisible(not enabled and bool(self._voice_reviews))
        self._retry_button.setVisible(not enabled and self._export_pending)
        if enabled:
            self._summary_button.setEnabled(False)
            self._chat_button.setEnabled(False)
        elif self._editor.segments:
            self._editor.clear()

    def _start_edit(self):
        if self._version is None:
            return
        if self._version.conflict:
            self._choose_version()
            return
        if not self._names_settled("редактирование транскрипции"):
            return
        names = self._job_names
        ids = dict.fromkeys([*unique_speakers(self._version.source), *unique_speakers(self._segments), *names])
        # A previous "continue without saving" applies to the global name fields as well.
        for sid, field in self._speaker_fields.items():
            field.setText(self._names.get(sid, ""))
        labels = {sid: f"{sid} · {names[sid]}" if sid in names else sid for sid in ids}
        self._editor.begin(self._segments, labels, not self._player_bar.isHidden())
        self._set_editing(True)

    def _cancel_edits(self):
        self._load_job(self._job_dir)

    def _save_edits(self) -> bool:
        if not self._editor.dirty and not self._export_pending:
            self._cancel_edits()
            return True
        stage = "Сохранение ручной версии"
        try:
            with job_write_lock(self._job_dir):
                if self._editor.dirty:
                    self._version = save_revision(self._job_dir, self._version, list(self._editor.segments))
                else:
                    self._version = load_transcript(self._job_dir)
                if not self._version.conflict:
                    stage = "Обновление экспортов"
                    self._export_pending = True
                    reexport(self._job_dir)
        except Exception as exc:
            detail = f"{stage}: {exc}"
            if self._export_pending and self._version.manual is not None:
                detail += " Ручная версия доступна в папке задания."
            self._set_status(detail, "#b23b35")
            QMessageBox.warning(self, stage, str(exc))
            return False
        self._load_job(self._job_dir)
        if self._version is None or self._export_pending:
            return False
        if self._version.conflict:
            self._set_status("Правки сохранены. Выберите версию после повторной обработки.", "#a66a00")
            return False
        self._set_status("Изменения сохранены. Экспорты MD, TXT, SRT и JSON обновлены.", "#2f7d52")
        return True

    def _retry_export(self):
        try:
            reexport(self._job_dir)
        except Exception as exc:
            self._set_status(f"Обновление экспортов: {exc}", "#b23b35")
            return
        self.load(self._job_dir)

    def _choose_version(self):
        box = QMessageBox(self)
        box.setWindowTitle("Конфликт версий транскрипции")
        box.setText("Какую версию использовать для просмотра, редактирования и экспорта?")
        saved = self._version.manual["segments"]
        source_rows = self._version.source
        box.setInformativeText(f"Реплик в ручной версии: {len(saved)}, в новой: {len(source_rows)}. "
                               "При выборе новой исходной ручная копия сохранится в папке edits.")
        details = []
        for title, rows in (("Ручная версия", saved), ("Новая исходная версия", source_rows)):
            details.append(title + "\n" + transcript_plain_text(rows, self._job_names))
        box.setDetailedText("\n".join(details))
        manual = box.addButton("Использовать ручную", QMessageBox.ButtonRole.AcceptRole)
        source = box.addButton("Использовать новую исходную", QMessageBox.ButtonRole.ActionRole)
        box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() not in (manual, source):
            return
        stage = "Сохранение выбора версии"
        try:
            with job_write_lock(self._job_dir):
                resolve_conflict(self._job_dir, self._version, keep_manual=box.clickedButton() is manual)
                stage = "Обновление экспортов"
                reexport(self._job_dir)
        except Exception as exc:
            self._load_job(self._job_dir)
            self._set_status(f"{stage}: {exc}", "#b23b35")
            self._retry_button.setVisible(not self._version.conflict if self._version else False)
            return
        self._load_job(self._job_dir)

    def settle_edits(self, action: str) -> bool:
        if self._editor.isHidden() or not (self._editor.dirty or self._export_pending):
            return True
        box = QMessageBox(self)
        box.setWindowTitle("Правки транскрипции")
        box.setText(f"Сохранить изменения и обновить экспорты перед действием «{action}»?")
        save = box.addButton("Сохранить", QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("Отбросить", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("Остаться в редакторе", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is save:
            return self._save_edits()
        if box.clickedButton() is discard:
            self._cancel_edits()
            return True
        return False

    def _save_names(self) -> None:
        if self._job_dir is None:
            return
        names = self._current_names()
        all_names = {sid: name for sid, name in self._job_names.items() if sid not in self._speaker_fields}
        all_names.update(names)
        try:
            with job_write_lock(self._job_dir):
                write_json_atomic(self._job_dir / "speakers.json", all_names)
                reexport(self._job_dir, all_names)
        except Exception as exc:  # show anything - the names stay on screen to retry
            QMessageBox.warning(self, "Не удалось сохранить", f"{type(exc).__name__}: {exc}")
            return
        self._names = names
        self._job_names = all_names
        self._load_voice_reviews()
        self._export_pending = False
        self._retry_button.hide()
        self._summary_button.setEnabled(True)
        self._chat_button.setEnabled(True)
        self._update_save_state()
        self._set_status("Имена сохранены, экспорт в MD/TXT/SRT/JSON обновлён.", "#2f7d52")

    def _names_settled(self, what: str) -> bool:
        """The model reads the saved result.md: names typed but not saved would be missing from it. False = stop."""
        if not self.settle_edits(what):
            return False
        if self._job_dir is None or not self._save_button.isEnabled():
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Несохранённые имена")
        box.setText(
            f"Имена спикеров изменены, но не сохранены. Следующее действие: {what}.\n\n"
            "Сохранить имена?"
        )
        save = box.addButton("Сохранить", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Продолжить без сохранения", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is None or box.clickedButton() is cancel:
            return False
        if box.clickedButton() is save:
            self._save_names()
            if self._save_button.isEnabled():  # saving failed - the warning was shown
                return False
        return True

    def _open_summary(self) -> None:
        if self._job_dir is not None and self._names_settled("саммари"):
            SummaryDialog(self, self._job_dir, self._title_label.text()).exec()

    def _open_chat(self) -> None:
        if self._job_dir is not None and self._names_settled("диалог"):
            ChatDialog(self, self._job_dir, self._title_label.text()).exec()

    def _rediarize(self) -> None:
        if self._job_dir is None:
            return
        if not self._names_settled("пересчёт спикеров"):
            return
        if not hf_token_present():
            QMessageBox.warning(
                self,
                self._rediarize_button.text().rstrip("…"),
                "Для диаризации нужен HF-токен — задайте его на экране «Настройки».",
            )
            return
        others_only = (self._meta.get("pipeline_config") or {}).get("channel_mode") == "me-others"
        count = len([sid for sid in unique_speakers(self._segments) if not others_only or sid != "Speaker_00"])
        dialog = (RediarizeDialog(self, self._has_diarization, count, others_only=True) if others_only else
                  RediarizeDialog(self, self._has_diarization, count))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            plan = rediarize_plan(self._job_dir, dialog.min_spin.value(), dialog.max_spin.value())
        except (OSError, ValueError, UnicodeError) as exc:
            QMessageBox.warning(self, dialog.windowTitle(), f"Не удалось прочитать задание: {exc}")
            return
        if plan is None:
            QMessageBox.warning(self, dialog.windowTitle(), "У задания нет распознанного текста.")
            return
        mode, kwargs = plan
        label = f"{self._title_label.text()} (спикеры {kwargs['min_speakers']}–{kwargs['max_speakers']})"
        self.runs_requested.emit([QueuedRun(mode=mode, kwargs=kwargs, label=label)])

    # --- search -----------------------------------------------------------------

    def _focus_search(self) -> None:
        self._search_field.setFocus()
        self._search_field.selectAll()

    def _update_search(self, keep_position: bool = False) -> None:
        needle = self._search_field.text()
        previous = self._match_index
        self._matches = []
        if needle:
            document = self._transcript.document()
            cursor = QTextCursor(document)
            while len(self._matches) < MAX_SEARCH_MATCHES:
                cursor = document.find(needle, cursor)
                if cursor.isNull():
                    break
                self._matches.append(QTextCursor(cursor))
        if not self._matches:
            self._match_index = -1
        elif keep_position and 0 <= previous < len(self._matches):
            self._match_index = previous
        else:
            self._match_index = 0
        self._show_matches(scroll=not keep_position)

    def _step_match(self, step: int) -> None:
        if not self._matches:
            self._update_search()
            return
        self._match_index = (self._match_index + step) % len(self._matches)
        self._show_matches(scroll=True)

    def _show_matches(self, scroll: bool) -> None:
        selections = []
        for index, cursor in enumerate(self._matches):
            selection = QTextEdit.ExtraSelection()
            selection.cursor = cursor
            selection.format.setBackground(QColor("#f5a623" if index == self._match_index else "#ffe58a"))
            selections.append(selection)
        self._transcript.setExtraSelections(selections)
        if self._search_field.text():
            self._match_label.setText(
                f"{self._match_index + 1} из {len(self._matches)}" if self._matches else "не найдено"
            )
        else:
            self._match_label.setText("")
        if scroll and self._match_index >= 0:
            cursor = QTextCursor(self._matches[self._match_index])
            cursor.clearSelection()
            self._transcript.setTextCursor(cursor)
            self._transcript.ensureCursorVisible()

    # --- playback -----------------------------------------------------------------

    def _ensure_player(self) -> bool:
        if self._player is not None:
            return True
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        except ImportError:
            return False
        self._audio_output = QAudioOutput(self)
        self._player = QMediaPlayer(self)
        self._player.setAudioOutput(self._audio_output)
        self._player.positionChanged.connect(self._on_position)
        self._player.durationChanged.connect(self._on_duration)
        self._player.playbackStateChanged.connect(self._on_playback_state)
        self._player.errorOccurred.connect(self._on_player_error)
        return True

    def _audio_source(self) -> Optional[Path]:
        if self._job_dir is None or self._mix_disabled():
            return None
        audio = find_job_audio(self._job_dir)
        if audio is not None:
            return audio
        original = self._meta.get("input_path")
        if original:
            source = resolve_input(self._job_dir, original)
            if source.exists():
                return source
        return None

    def _mix_disabled(self) -> bool:
        config = self._meta.get("pipeline_config")
        return isinstance(config, dict) and config.get("save_mix") is False

    def _load_audio(self) -> None:
        source = self._audio_source()
        if source is None:
            self._player_bar.hide()
            self._player_note.setText(
                "Общий микс не сохранён — воспроизведение в плеере недоступно."
                if self._mix_disabled() else "Аудио задания не найдено — воспроизведение недоступно."
            )
            self._player_note.show()
            self._set_sample_buttons_enabled(False)
            return
        if not self._ensure_player():
            self._player_bar.hide()
            self._player_note.setText("Воспроизведение недоступно: в установке PySide6 нет QtMultimedia.")
            self._player_note.show()
            self._set_sample_buttons_enabled(False)
            return
        self._player.stop()
        self._stop_at_ms = None
        self._player.setSource(QUrl.fromLocalFile(str(source)))
        self._player_note.hide()
        self._player_bar.show()
        self._set_sample_buttons_enabled(True)

    def _set_sample_buttons_enabled(self, enabled: bool) -> None:
        for row in range(self._speakers_grid.rowCount()):
            item = self._speakers_grid.itemAtPosition(row, 0)
            if item is not None and item.widget() is not None:
                item.widget().setEnabled(enabled)

    def _play_from(self, seconds: float, until: Optional[float] = None) -> None:
        if self._player is None or self._player_bar.isHidden():
            return
        self._player.setPosition(int(seconds * 1000))
        self._stop_at_ms = int(until * 1000) if until is not None else None
        self._player.play()

    def _play_sample(self, speaker_id: str) -> None:
        sample = sample_range(self._segments, speaker_id)
        if sample is not None:
            self._play_from(*sample)

    def _on_anchor(self, url: QUrl) -> None:
        target = url.toString()
        if target.startswith("t:"):
            try:
                self._play_from(float(target[2:]))
            except ValueError:
                pass

    def _toggle_play(self) -> None:
        if self._player is None:
            return
        from PySide6.QtMultimedia import QMediaPlayer

        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._player.pause()
        else:
            self._stop_at_ms = None
            self._player.play()

    def _on_position(self, position: int) -> None:
        if self._stop_at_ms is not None and position >= self._stop_at_ms:
            self._stop_at_ms = None
            self._player.pause()
        if not self._slider_dragging:
            self._slider.setValue(position)
        duration = self._player.duration() if self._player is not None else 0
        self._position_label.setText(
            f"{format_timestamp(position / 1000)} / {format_timestamp(duration / 1000)}"
        )

    def _on_duration(self, duration: int) -> None:
        self._slider.setRange(0, max(0, duration))
        self._on_position(self._player.position())

    def _on_playback_state(self, state) -> None:
        from PySide6.QtMultimedia import QMediaPlayer

        self._play_button.setText("⏸" if state == QMediaPlayer.PlaybackState.PlayingState else "▶")

    def _on_player_error(self, _error, message: str) -> None:
        self._player_note.setText(f"Не удалось воспроизвести аудио: {message}")
        self._player_note.show()

    def _on_slider_pressed(self) -> None:
        self._slider_dragging = True

    def _on_slider_released(self) -> None:
        self._slider_dragging = False
        if self._player is not None:
            self._stop_at_ms = None
            self._player.setPosition(self._slider.value())

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        if not event.spontaneous():
            self._cancel_voice_work()
        if self._player is None:
            return
        if event.spontaneous():
            # The window was minimized - keep the position, just stop the sound.
            self._player.pause()
            return
        # Left the screen: release the file, or Windows would keep it locked
        # and deleting this job from History would fail. load() sets it again.
        self._player.stop()
        self._player.setSource(QUrl())
        self._player_bar.hide()
        self._set_sample_buttons_enabled(False)

    # --- misc -----------------------------------------------------------------------

    def _set_status(self, text: str, color: str) -> None:
        self._status_label.setText(text)
        self._status_label.setStyleSheet(f"color: {color};")
# [SEMANTIC-END] GUI:RESULT_SCREEN
