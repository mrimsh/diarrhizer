"""Playback, explicit enrollment and read-only voice comparisons on one timeline."""

from array import array
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QProcess, QSignalBlocker, Qt, QTime, QUrl, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QScrollBar,
    QSizePolicy,
    QTimeEdit,
    QVBoxLayout,
    QWidget,
)

from diarrhizer.adapters.ffmpeg import voice_envelope_command
from diarrhizer.adapters.speaker_embedding import EMBEDDING_MODEL
from diarrhizer.export.turns import format_timestamp
from diarrhizer.members import roster
from diarrhizer.projects import TEAM_FILE, iter_job_dirs
from diarrhizer.voice_profiles import (
    MAX_REFERENCES,
    MIN_CLIP_SECONDS,
    MIN_MARGIN,
    MIN_SIMILARITY,
    read_voice_profiles,
    voice_references,
)
from diarrhizer.voice_recording import Recording, job_recordings, save_interval
from diarrhizer_gui.child_process import ChildProcess
from diarrhizer_gui.child_tasks import run_recording_task
from diarrhizer_gui.screens.voice_timeline import VoiceTimeline

ERRORS = (OSError, ValueError, RuntimeError)


def _row(*widgets):
    row = QHBoxLayout()
    for w in widgets:
        if w is None:
            row.addStretch()
        else:
            row.addWidget(w)
    return row


def _button(text, callback):
    button = QPushButton(text)
    button.setAutoDefault(False)
    button.clicked.connect(callback)
    return button


def _combo():
    combo = QComboBox()
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    return combo


# [SEMANTIC-BEGIN] GUI:VOICE_RECORDING
# @purpose: Choose a job or file, listen to a range and compare or enroll voices
# @description: Keep one independent player on the analyzed source. Reject results from stale
#   sources or changed scopes. A comparison never updates a transcript or a participant.
#   Decode an amplitude envelope asynchronously, discarding it on a source change.
#   Count identical project and team copies once so they do not compete with themselves.
# @inputs: roster snapshot, optional job and playhead, participant selection
# @outputs: saved name signal, playback and per-voice timeline
# @sideEffects: Starts a cancellable child, writes only after explicit sample enrollment
# @errors: Surface decoding, playback, selection and revision failures in the panel
# @see: VOICE:INTERVAL, VOICE:TIMELINE, GUI:VOICE_TIMELINE, GUI:CHILD_TASKS
class VoiceRecordingPanel(QWidget):
    saved = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.worker = self.player = self.source = self.preview = None
        self.stop_at = self.pending = None
        self.snapshot = ([], {})
        self.selected = []
        self.sources = []
        self.scope = None
        self._frames = []
        self._names = []
        self.track = _combo()
        self.track.currentIndexChanged.connect(self._switch)
        self.title = QLabel("Откройте звонок или файл")
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.open_call = _button("Звонок…", self._choose_job)
        self.open_audio = _button("Файл…", self._choose_file)
        self.timeline = VoiceTimeline()
        self.timeline.seek.connect(self._seek)
        self.timeline.selected.connect(self.select)
        self.timeline.listen.connect(self.listen)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.timeline)
        self.scroll.setMinimumHeight(118)
        self.pan = QScrollBar(Qt.Orientation.Horizontal)
        self.pan.valueChanged.connect(self._pan)
        self.timeline.viewport_changed.connect(self._viewport)
        self.pan.hide()
        self.clock = QLabel("00:00:00 / 00:00:00")
        self.toggle = _button("Пуск", self._toggle)
        self.toggle.setToolTip("Воспроизвести с текущей позиции или приостановить")
        self.start, self.end = QTimeEdit(), QTimeEdit()
        for edit in (self.start, self.end):
            edit.setDisplayFormat("HH:mm:ss.zzz")
            edit.timeChanged.connect(self._bounds)
        self.play = _button("Слушать отрезок", lambda: self.listen(*self.timeline.bounds))
        self.length = QLabel()
        self.person = _combo()
        self.person.setEditable(True)
        self.person.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.person.lineEdit().setPlaceholderText("Выберите или введите имя")
        self.person.currentTextChanged.connect(self._controls)
        self.enroll = _button("Сохранить образец", self._enroll)
        self.compare = _button("Сравнить голоса", self._compare)
        self.enroll.setObjectName("Primary")
        self.compare.setObjectName("Primary")
        self.cancel = _button("Отменить анализ", self.cancel_analysis)
        self.only = QCheckBox("Только выбранные")
        self.only.toggled.connect(self._filter)
        self.project = QCheckBox("Голоса проекта")
        self.project.setToolTip("Также сравнивать с профилями из корня проекта, не копируя участников")
        self.project.toggled.connect(self._clear)
        self.note = QLabel()
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(38)
        self.help = QLabel("Протяните мышью по шкале или задайте время. Для образца нужны хотя бы 3 с "
                           "одного голоса без пауз и наложений.")
        self.help.setWordWrap(True)
        self.legend = QLabel(f"Насыщенный цвет — сходство от {MIN_SIMILARITY:.2f} с отрывом от {MIN_MARGIN:.2f}. "
                             "Бледный — сходство без уверенного совпадения. Двойной щелчок — прослушать.")
        self.legend.setWordWrap(True)
        layout = QVBoxLayout(self)
        header = _row(self.title, self.open_call, self.open_audio)
        header.setStretch(0, 1)
        layout.addLayout(header)
        layout.addLayout(_row(QLabel("Источник"), self.track))
        layout.addLayout(_row(self.compare, self.cancel, self.only, self.project, None))
        layout.addWidget(self.scroll, 1)
        layout.addWidget(self.pan)
        layout.addLayout(_row(self.toggle, self.clock, None,
                              _button("−", lambda: self.timeline.zoom(2)),
                              _button("+", lambda: self.timeline.zoom(.5)),
                              _button("Выделение крупнее", self._focus),
                              _button("Вся запись", lambda: self.timeline.zoom(float("inf")))))
        layout.addWidget(self.legend)
        layout.addWidget(self.help)
        layout.addLayout(_row(QLabel("От"), self.start, QLabel("До"), self.end, self.length, None, self.play))
        layout.addLayout(_row(QLabel("Участник"), self.person, self.enroll))
        layout.addWidget(self.note)
        self._controls()

    def set_roster(self, scope, snapshot):
        self.cancel_analysis()
        if self.scope != scope:
            self.project.setChecked(False)
        self.scope, self.snapshot = scope, snapshot
        self.project.setVisible((scope / TEAM_FILE).is_file())
        self.person.clear()
        self.person.addItems(snapshot[0])
        self.person.setCurrentIndex(-1)
        self._clear()

    def set_selection(self, names):
        self.selected = names
        if len(names) == 1:
            self.person.setCurrentText(names[0])
        else:
            self.person.setCurrentIndex(-1)
            self.person.clearEditText()
        self._filter()

    def _filter(self):
        names = [name for name in self._names if not self.only.isChecked() or name in self.selected]
        self.timeline.show_scores(names, self._frames)
        if self._names:
            self.note.setText(f"Показано голосов {len(names)} из {len(self._names)}. "
                              "Для оценки наведите курсор на участок шкалы." if names else
                              "Среди выбранных участников нет профилей. Выберите другие имена или отключите фильтр.")

    def _clear(self):
        self._names, self._frames = [], []
        self._filter()
        self.note.clear()
        self._controls()

    def _choose_job(self):
        from PySide6.QtWidgets import QInputDialog

        try:
            jobs = sorted((p for p in iter_job_dirs(self.scope) if (p / "merged/segments.json").is_file()),
                          reverse=True)
            if not jobs:
                raise ValueError("В этой папке нет готовых звонков. Выберите файл записи.")
            paths = [str(p.relative_to(self.scope)) for p in jobs]
            item, ok = QInputDialog.getItem(self, "Открыть звонок", "Запись", paths, 0, False)
            if ok:
                self.open_job(jobs[paths.index(item)])
        except ERRORS as exc:
            self.note.setText(str(exc))

    def _choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Открыть запись")
        if path:
            self.open_sources([Recording(Path(path), label="Аудиодорожка 1")])

    def open_job(self, job, position=0.):
        sources = job_recordings(job)
        if not sources:
            raise ValueError("Нет доступных аудиодорожек звонка. Можно открыть файл записи.")
        self.open_sources(sources, position)

    def open_sources(self, sources, position=0., channel="", track=1, excerpt=None):
        if type(track) is not int or track < 1:
            raise ValueError("Некорректный номер аудиодорожки.")
        self.cancel_analysis()
        self._release_player()
        self.sources = sources
        self.pending = (position, excerpt, track)
        with QSignalBlocker(self.track):
            self.track.clear()
            self.track.addItems([s.label for s in sources])
            self.track.setCurrentIndex(next((i for i, s in enumerate(sources) if s.channel == channel), 0))
        self._switch()

    def _switch(self):
        index = self.track.currentIndex()
        if index < 0:
            return
        self.cancel_analysis()
        self._stop_preview()
        self.stop_at = None
        self.source = self.sources[index]
        self.timeline.reset(0)
        self._clear()
        if not self.source.job:
            self.note.setText("Файл без разметки. Перед сохранением прослушайте выделение и проверьте, "
                              "что говорит один человек.")
        path = self.source.path
        self.title.setText(self.source.job.name if self.source.job else path.name)
        self.title.setToolTip(str(path))
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        except ImportError:
            self.note.setText("Для прослушивания и выбора границ нужен модуль QtMultimedia.")
            return
        if self.player and not self.source.job:
            self.player.pause()
            self.player.setActiveAudioTrack(index)
            self._ready(self.player.duration())
            return
        self._release_player()
        player = self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(player)
        player.setAudioOutput(self.audio)
        player.positionChanged.connect(self._position)
        player.durationChanged.connect(self._ready)
        player.errorOccurred.connect(self._error)
        player.playbackStateChanged.connect(self._state)
        player.tracksChanged.connect(self._tracks)
        player.setSource(QUrl.fromLocalFile(str(path.resolve())))

    def _tracks(self):
        if self.sender() != self.player:
            return
        count = len(self.player.audioTracks())
        if not count:
            return
        if self.source.job:
            if self.player.activeAudioTrack() != self.source.track - 1:
                self.player.setActiveAudioTrack(self.source.track - 1)
            return
        if count > 1 and len(self.sources) == 1:
            for i in range(2, count + 1):
                self.sources.append(replace(self.sources[0], track=i, label=f"Аудиодорожка {i}"))
                self.track.addItem(self.sources[-1].label)
        index = self.pending[2] - 1 if self.pending else self.track.currentIndex()
        if index >= count:
            self.pending = None
            self.note.setText("В записи нет сохранённой дорожки.")
            return
        with QSignalBlocker(self.track):
            self.track.setCurrentIndex(index)
        self.source = self.sources[index]
        if self.player.activeAudioTrack() != index:
            self.player.setActiveAudioTrack(index)
        if self.player.duration() and not self.timeline.duration:
            self._ready(self.player.duration())

    def _ready(self, ms):
        if not ms or not self.player or self.sender() not in (None, self.player, self.track):
            return
        if self.pending and self.pending[2] > len(self.sources):
            return
        if self.timeline.duration and not self.pending:
            return
        duration = ms / 1000
        self.timeline.reset(duration)
        self._envelope()
        for edit in (self.start, self.end):
            with QSignalBlocker(edit):
                edit.setMaximumTime(QTime.fromMSecsSinceStartOfDay(min(ms, 86399999)))
        position, excerpt, _ = self.pending or (0., None, 1)
        self.pending = None
        position = min(position, max(0., duration - 3))
        self.select(position, min(duration, position + 6))
        self._seek(position)
        self._position(round(position * 1000))
        if excerpt:
            self.select(*excerpt)
            self._focus()
            self.listen(*excerpt)

    def _stop_preview(self):
        process, self.preview = self.preview, None
        if process:
            process.kill()
            process.deleteLater()

    def _envelope(self):
        self._stop_preview()
        try:
            command = voice_envelope_command(self.source.path, self.source.track)
        except OSError:
            return
        if not command:
            return
        process = self.preview = QProcess(self)

        def finished(code, status):
            if self.preview is not process:
                return
            self.preview = None
            data = bytes(process.readAllStandardOutput())
            process.deleteLater()
            if not code and status == QProcess.ExitStatus.NormalExit and len(data) % 4 == 0:
                self.timeline.envelope = array("f", data)
                self.timeline.update()

        process.finished.connect(finished)
        process.start(command[0], command[1:])

    def _error(self, _code, message):
        if self.sender() == self.player:
            self.note.setText(f"Ошибка воспроизведения. {message}")

    def _state(self, state):
        if self.sender() == self.player:
            self.toggle.setText("Пауза" if state == self.player.PlaybackState.PlayingState else "Пуск")

    def _position(self, ms):
        if not self.player or self.sender() not in (None, self.player, self.track):
            return
        t = ms / 1000
        self.timeline.position = t
        self.clock.setText(f"{format_timestamp(t)} / {format_timestamp(self.timeline.duration)}")
        self.timeline.update()
        if self.stop_at is not None and t >= self.stop_at:
            self.stop_at = None
            self.player.pause()

    def _seek(self, time):
        self.stop_at = None
        if self.player:
            self.player.setPosition(round(time * 1000))

    def listen(self, start, end):
        if self.player and start < end:
            self._seek(start)
            self.stop_at = end
            self.player.play()

    def _toggle(self):
        if self.player.isPlaying():
            self.player.pause()
        else:
            self.stop_at = None
            self.player.play()

    def _release_player(self):
        self._stop_preview()
        self.stop_at = None
        player, self.player = self.player, None
        if player:
            player.stop()
            player.setSource(QUrl())
            player.deleteLater()
        self.toggle.setText("Пуск")

    def _focus(self):
        a, b = self.timeline.bounds
        if self.timeline.span:
            self.timeline.zoom(max(10., (b - a) * 2) / self.timeline.span)

    def _viewport(self):
        with QSignalBlocker(self.pan):
            self.pan.setMaximum(round((self.timeline.duration - self.timeline.span) * 1000))
            self.pan.setPageStep(round(self.timeline.span * 1000))
            self.pan.setValue(round(self.timeline.offset * 1000))
            self.pan.setVisible(self.pan.maximum() > 0)

    def _pan(self, value):
        self.timeline.offset = value / 1000
        self.timeline.update()

    def select(self, start, end):
        for edit, value in ((self.start, start), (self.end, end)):
            with QSignalBlocker(edit):
                edit.setTime(QTime.fromMSecsSinceStartOfDay(min(86399999, max(0, round(value * 1000)))))
        self._bounds()

    def _bounds(self):
        a, b = (edit.time().msecsSinceStartOfDay() / 1000 for edit in (self.start, self.end))
        self.timeline.bounds = (a, b)
        self.timeline.update()
        self.length.setText(f"{max(0, b - a):.2f} с")
        self._controls()

    def _controls(self):
        free = self.worker is None
        ready = bool(self.timeline.duration)
        a, b = self.timeline.bounds
        for w in (self.open_audio, self.open_call, self.track, self.project, self.person):
            w.setEnabled(free)
        for w in (self.toggle, self.start, self.end):
            w.setEnabled(ready)
        self.play.setEnabled(ready and b > a)
        self.enroll.setEnabled(ready and free and round(b - a, 3) >= MIN_CLIP_SECONDS
                               and bool(self.person.currentText().strip()))
        self.compare.setEnabled(ready and free)
        self.cancel.setVisible(not free)

    def _references(self):
        refs = voice_references(self.snapshot[1])
        if self.project.isChecked():
            additional = voice_references(read_voice_profiles(self.scope.parent))
            for name, samples in additional.items():
                if refs.get(name) == samples:
                    continue
                if name in refs:
                    label = f"{name} (проект)"
                    i = 2
                    while label in refs or label in additional:
                        label = f"{name} (проект {i})"
                        i += 1
                    name = label
                refs[name] = samples
        return refs

    def _compare(self):
        try:
            refs = self._references()
            if not refs:
                raise ValueError("Сначала сохраните голос хотя бы одного участника.")
            self._run("", (0., self.timeline.duration), refs)
        except ERRORS as exc:
            self.note.setText(str(exc))

    def _enroll(self):
        name = self.person.currentText().strip()
        profile = self.snapshot[1].get(name, {})
        if not isinstance(profile, dict) or not isinstance(profile.get("samples", {}), dict):
            self.note.setText("Проверьте существующий профиль участника.")
            return
        if any(p.casefold() == name.casefold() and p != name for p in self.snapshot[0]):
            self.note.setText("Выберите уже существующее имя из списка.")
            return
        if profile.get("samples") and profile.get("model") != EMBEDDING_MODEL:
            self.note.setText("В профиле образцы другой модели. Выберите другое имя или очистите профиль.")
            return
        if (len(profile.get("samples", {})) >= MAX_REFERENCES
                and QMessageBox.question(self, "Профиль заполнен", "Если выделение новое, самый старый образец "
                                         "будет заменён. Продолжить?", defaultButton=QMessageBox.StandardButton.No)
                != QMessageBox.StandardButton.Yes):
            return
        self._run(name, self.timeline.bounds, None)

    def _run(self, name, bounds, references):
        try:
            revision = self.source.revision()
            if self.snapshot != roster(self.scope):
                raise ValueError("Список изменился. Обновите участников.")
            worker = ChildProcess(run_recording_task, (self.source, bounds, references), self)
            self.worker = worker
            self._controls()
            self.note.setText("Анализ голоса на этом компьютере… При первом запуске может загружаться модель.")
            replies = []

            def receive(msg):
                if self.worker is not worker:
                    return
                if msg[0] == "progress":
                    self.note.setText(f"Сравниваем голоса · {msg[1]} из {msg[2]}")
                else:
                    replies.append(msg)

            worker.message.connect(receive)
            worker.exited.connect(lambda code: self._finish(worker, code, replies, name, bounds, revision, references))
            worker.start()
        except ERRORS as exc:
            self.worker = None
            self._controls()
            self.note.setText(str(exc))

    def _finish(self, worker, code, replies, name, bounds, revision, references):
        worker.deleteLater()
        if worker is not self.worker:
            return
        self.worker = None
        self._controls()
        try:
            if code or not replies or replies[-1][0] != "finished":
                raise ValueError(replies[-1][-1] if replies else f"Процесс анализа завершился с кодом {code}.")
            result = replies[-1][1]
            if name:
                save_interval(self.scope, name, self.source, *bounds, result, revision, self.snapshot)
                self.saved.emit(name)
                self.note.setText(f"Образец сохранён в профиле «{name}». Послушать его можно на вкладке «Профиль».")
            else:
                if (revision != self.source.revision() or self.snapshot != roster(self.scope)
                        or references != self._references()):
                    raise ValueError("Источники изменились. Повторите сравнение.")
                self._names = list(references)
                self._frames = result
                self._filter()
                if not result:
                    self.note.setText("Не найдено подходящих фрагментов речи.")
        except ERRORS as exc:
            self.note.setText(str(exc))

    def cancel_analysis(self):
        if self.worker:
            worker, self.worker = self.worker, None
            worker.kill()
            self.note.setText("Анализ отменён.")
            self._controls()

    def shutdown(self):
        self.cancel_analysis()
        self._release_player()
# [SEMANTIC-END] GUI:VOICE_RECORDING
