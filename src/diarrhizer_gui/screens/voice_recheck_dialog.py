"""Preview and approve speaker regrouping on an existing result."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from diarrhizer.export.turns import format_timestamp
from diarrhizer.pipeline.voice_recheck import propose_regrouping
from diarrhizer_gui.child_process import ChildProcess
from diarrhizer_gui.child_tasks import run_recording_task

CHECKED = Qt.CheckState.Checked
EMPTY = Qt.CheckState.Unchecked


# [SEMANTIC-BEGIN] GUI:VOICE_REGROUP
# @purpose: Inspect call-wide speaker corrections before committing a manual revision
# @description: Run profile comparison in a cancellable child, then show only safe word
#   ranges. Changes contradicting a saved name require an explicit selection.
# @inputs: current transcript and names, diarized recording and fixed profile snapshot
# @outputs: approved corrections and playback requests
# @sideEffects: Child reads audio and loads the model. No job writes.
# @see: VOICE:REGROUP, GUI:RESULT_SCREEN, GUI:CHILD_TASKS
class VoiceRecheckDialog(QDialog):
    play_requested = Signal(float, float)

    def __init__(self, parent, version, names, recording, references, playable):
        super().__init__(parent)
        self.setWindowTitle("Перепроверка спикеров по голосовым профилям")
        self.resize(960, 500)
        self.setStyleSheet("""
            QTreeWidget { background: white; alternate-background-color: #f5f7fa;
                color: #25354a; border: 1px solid #cbd4de; border-radius: 5px; }
            QHeaderView::section { background: #e6ecf3; color: #25354a; padding: 7px; border: none; }
            QTreeWidget::item { padding: 6px 2px; }
            QTreeWidget::item:selected { background: #fbeadf; color: #783b16; }
            QPushButton { padding: 5px 10px; }
            QPushButton#Apply:enabled { background: #a85520; color: white; border-radius: 4px; }
        """)
        self.version = version
        self.names = names
        self.channel = recording.channel
        self.changes = []
        self.worker = None
        self.status = QLabel("Сравниваем голоса по всему звонку…")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.rows = QTreeWidget()
        self.rows.setRootIsDecorated(False)
        self.rows.setAlternatingRowColors(True)
        self.rows.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.rows.setHeaderLabels(["Время", "Сейчас", "Профиль", "Сходство", "Реплика"])
        for i, width in enumerate((112, 174, 145, 82)):
            self.rows.setColumnWidth(i, width)
        self.rows.itemChanged.connect(self._update)
        self.listen = QPushButton("Прослушать")
        self.listen.setEnabled(playable)
        self.listen.clicked.connect(self._play)
        if playable:
            self.rows.itemDoubleClicked.connect(self._play)
        self.choose = QPushButton("Выбрать все")
        self.choose.clicked.connect(lambda: self._select(CHECKED))
        self.clear = QPushButton("Снять выбор")
        self.clear.clicked.connect(lambda: self._select(EMPTY))
        self.save = QPushButton("Применить выбранные")
        self.save.setObjectName("Apply")
        self.save.setEnabled(False)
        self.save.clicked.connect(self.accept)
        cancel = QPushButton("Отмена")
        cancel.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        for button in (self.listen, self.choose, self.clear, self.save, cancel):
            button.setAutoDefault(False)
            buttons.addWidget(button)
        buttons.insertStretch(3)
        layout = QVBoxLayout(self)
        layout.addWidget(self.status)
        layout.addWidget(self.progress)
        layout.addWidget(self.rows)
        hint = QLabel("Реплики одного профиля получат общую метку на своей дорожке. Изменения сохранятся "
                      "в ручной версии и экспортах. Исходная расшифровка останется доступна.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        layout.addLayout(buttons)
        duration = max(s.get("end", 0) for s in version.segments)
        cuts = [s["start"] for s in version.segments if (s.get("channel") or "") == self.channel and "start" in s]
        self.worker = ChildProcess(run_recording_task, (recording, (0., duration), references, cuts), self)
        self.reply = None
        self.worker.message.connect(self._receive)
        self.worker.exited.connect(self._finish)

    def _receive(self, msg):
        if msg[0] == "progress":
            self.progress.setRange(0, msg[2])
            self.progress.setValue(msg[1])
        else:
            self.reply = msg

    def _finish(self, code):
        if not self.worker:
            return
        self.worker = None
        self.progress.hide()
        if code or not self.reply or self.reply[0] != "finished":
            error = self.reply[-1] if self.reply else f"код {code}"
            self.status.setText(f"Не удалось сравнить голоса. {error}")
            return
        self.changes = propose_regrouping(self.version, self.names, self.reply[1], self.channel)
        if not self.changes:
            self.status.setText("Нет уверенных исправлений для слов с точными таймкодами. Запись не изменена.")
            return
        self.rows.blockSignals(True)
        for change in self.changes:
            old = self.names.get(change.speaker)
            label = f"{old} · {change.speaker}" if old else change.speaker
            row = QTreeWidgetItem([format_timestamp(change.start), label, change.name,
                                   f"{change.score:.2f}", change.text])
            row.setToolTip(4, change.text)
            row.setCheckState(0, EMPTY if old and old != change.name else CHECKED)
            self.rows.addTopLevelItem(row)
        self.rows.blockSignals(False)
        self.rows.setCurrentItem(self.rows.topLevelItem(0))
        self.status.setText(f"Фрагментов для проверки — {len(self.changes)}. "
                            "Если имя меняется, отметьте реплику вручную.")
        self.resize(self.width(), min(670, 245 + 32 * len(self.changes)))
        self._update()

    def _play(self):
        item = self.rows.currentItem()
        if item:
            change = self.changes[self.rows.indexOfTopLevelItem(item)]
            self.play_requested.emit(change.start, change.end)

    def _select(self, state):
        self.rows.blockSignals(True)
        for i in range(self.rows.topLevelItemCount()):
            self.rows.topLevelItem(i).setCheckState(0, state)
        self.rows.blockSignals(False)
        self._update()

    def approved(self):
        return [c for i, c in enumerate(self.changes) if self.rows.topLevelItem(i).checkState(0) == CHECKED]

    def _update(self):
        n = len(self.approved())
        self.save.setText(f"Применить выбранные ({n})")
        self.save.setEnabled(n > 0)

    def done(self, result):
        if self.worker:
            worker, self.worker = self.worker, None
            worker.kill()
        super().done(result)
# [SEMANTIC-END] GUI:VOICE_REGROUP
