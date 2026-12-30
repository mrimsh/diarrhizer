"""Participant directory, voice reference details and timeline for the results library."""

from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from diarrhizer.adapters.speaker_embedding import EMBEDDING_MODEL
from diarrhizer.artifacts import digest
from diarrhizer.export.turns import format_timestamp
from diarrhizer.members import (
    edit_member,
    library_root,
    member_scopes,
    roster,
    transfer_members,
)
from diarrhizer.projects import iter_job_dirs
from diarrhizer.voice_profiles import MAX_REFERENCES, recording_identity
from diarrhizer.voice_recording import Recording, job_recordings
from diarrhizer_gui.screens.voice_recording_panel import (
    ERRORS,
    VoiceRecordingPanel,
    _button,
    _combo,
    _row,
)

ROLE = Qt.ItemDataRole.UserRole

STYLE = """
QDialog#Members { background: #f5f6f8; }
QDialog#Members QLabel, QDialog#Members QCheckBox { color: #25354a; }
QDialog#Members QPushButton { background: white; border: 1px solid #c9d1dc; border-radius: 5px;
                            color: #25354a; padding: 5px 9px; }
QDialog#Members QPushButton:hover { background: #fff5ed; border-color: #a85520; }
QDialog#Members QPushButton#Primary { color: white; background: #a85520; border-color: #a85520; }
QDialog#Members QPushButton#Primary:hover { background: #8d4418; }
QDialog#Members QPushButton:disabled, QDialog#Members QPushButton#Primary:disabled {
    background: #eceff3; color: #788398; border-color: #d9dfe8; }
QDialog#Members QTabWidget::pane, QDialog#Members QListWidget, QDialog#Members QScrollArea {
    background: white; color: #25354a; border: 1px solid #d6dde6; border-radius: 6px; }
QDialog#Members QTabBar::tab { background: #e5eaf1; color: #435570; padding: 8px 16px; }
QDialog#Members QTabBar::tab:selected { background: white; color: #914415; border-top: 2px solid #a85520; }
QDialog#Members QListWidget::item { padding: 7px 6px; }
QDialog#Members QListWidget::item:selected { background: #fbeadf; color: #783b16; }
QDialog#Members QLineEdit, QDialog#Members QTimeEdit, QDialog#Members QComboBox {
    background: white; color: #25354a; border: 1px solid #cbd4de; border-radius: 4px; padding: 4px; }
QDialog#Members QComboBox QLineEdit { padding: 0; border: none; }
"""


def _samples(profile):
    samples = profile.get("samples") if isinstance(profile, dict) else None
    return samples if isinstance(samples, dict) else {}


def _label(text=""):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


# [SEMANTIC-BEGIN] GUI:MEMBERS
# @purpose: Manage voice references and transfer selected participants between library scopes
# @description: A roster is local to one team, project root or ungrouped library. Preview
#   source excerpts from verified jobs or explicitly reopened files. Old samples remain usable.
# @inputs: current scope, optional job and player position, optional participant to inspect
# @outputs: changed flag, refreshed participants and saved samples
# @sideEffects: Explicit edits only. Never renames speakers in a transcript or moves audio.
# @errors: Show conflicts and unavailable audio without guessing another source
# @see: LIBRARY:MEMBERS, GUI:VOICE_RECORDING, GUI:RESULT_SCREEN, GUI:PROJECT_SETTINGS
class MemberDialog(QDialog):
    def __init__(self, parent, scope: Path, job: Path | None = None, position=0., *, member=None):
        super().__init__(parent)
        self.setObjectName("Members")
        self.setStyleSheet(STYLE)
        self.setWindowTitle("Участники и голосовые профили")
        self.setSizeGripEnabled(True)
        self.resize(1070, 660)
        self.changed = False
        self.root = library_root(scope)
        self.scopes = member_scopes(self.root)
        self.folder = _combo()
        for path, title in self.scopes.items():
            self.folder.addItem(title, path)
        self.folder.setCurrentIndex(list(self.scopes).index(scope))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Найти участника")
        self.search.setClearButtonEnabled(True)
        self.people = QListWidget()
        self.people.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.people.setAccessibleName("Участники и число образцов")
        self.add = _button("Добавить", self._add)
        self.rename = _button("Изменить имя", self._rename)
        self.remove = _button("Удалить", self._remove)
        self.copy = _button("Копировать…", lambda: self._transfer(False))
        self.move = _button("Переместить…", lambda: self._transfer(True))
        self.count = _label()
        self.transfer_hint = _label("Ctrl или Shift — выбор нескольких имён. При переносе сохраняются все образцы.")
        self.transfer_hint.setStyleSheet("color:#667085")
        left = QWidget()
        left.setMinimumWidth(270)
        left.setMaximumWidth(315)
        side = QVBoxLayout(left)
        side.setContentsMargins(0, 0, 0, 0)
        side.addWidget(_label("Проект или команда"))
        side.addLayout(_row(self.folder, _button("Обновить", self._refresh)))
        side.addWidget(self.search)
        side.addWidget(self.people, 1)
        side.addWidget(self.count)
        side.addLayout(_row(self.add, self.rename, self.remove))
        side.addLayout(_row(self.copy, self.move))
        side.addWidget(self.transfer_hint)

        self.tabs = QTabWidget()
        profile = QWidget()
        detail = QVBoxLayout(profile)
        self.person = _label()
        self.person.setStyleSheet("font-weight:600;font-size:18px")
        self.model = _label()
        self.samples = QListWidget()
        self.samples.setAccessibleName("Сохранённые образцы")
        self.samples.setWordWrap(True)
        self.inspect = _button("Послушать", self._listen)
        self.discard = _button("Удалить образец", self._discard)
        self.clear = _button("Очистить профиль", self._clear)
        self.new = _button("Добавить из записи…", lambda: self.tabs.setCurrentIndex(1))
        self.new.setObjectName("Primary")
        detail.addWidget(self.person)
        detail.addWidget(self.model)
        detail.addWidget(self.samples, 1)
        detail.addLayout(_row(self.inspect, self.discard, self.clear, None))
        detail.addWidget(_label("Образец хранит признаки голоса. Для прослушивания нужна исходная запись. "
                                "Удаление образца не меняет сохранённые звонки."))
        detail.addWidget(self.new)
        self.audio = VoiceRecordingPanel(self)
        self.tabs.addTab(profile, "Профиль")
        self.tabs.addTab(self.audio, "Запись и совпадения")
        self.tabs.currentChanged.connect(self._tab_changed)
        self.status = _label("Изменения сохраняются сразу. Имена в готовых расшифровках остаются прежними.")
        close = _button("Закрыть", self.accept)
        body = QHBoxLayout()
        body.addWidget(left, 1)
        body.addWidget(self.tabs, 3)
        outer = QVBoxLayout(self)
        outer.addLayout(body, 1)
        bottom = _row(self.status, close)
        bottom.setStretch(0, 1)
        outer.addLayout(bottom)
        self.folder.currentIndexChanged.connect(self._refresh)
        self.people.itemSelectionChanged.connect(self._show_profile)
        self.search.textChanged.connect(self._filter)
        self.samples.currentRowChanged.connect(self._sample_buttons)
        self.audio.saved.connect(self._saved)
        self._reload([member] if member else [])
        if job:
            if not member:
                self.people.clearSelection()
                self.tabs.setCurrentIndex(1)
            try:
                self.audio.open_job(job, position)
            except ERRORS as exc:
                self.audio.note.setText(str(exc))

    @property
    def scope(self):
        return self.folder.currentData()

    def selected(self):
        return [item.data(ROLE) for item in self.people.selectedItems() if not item.isHidden()]

    def _refresh(self):
        self.search.clear()
        try:
            self._reload([])
        except ERRORS as exc:
            self.audio.shutdown()
            self.reject()
            QMessageBox.warning(self.parentWidget(), "Участники", str(exc))

    def _reload(self, selection):
        self.snapshot = roster(self.scope)
        names, profiles = self.snapshot
        self.audio.set_roster(self.scope, self.snapshot)
        with QSignalBlocker(self.people):
            self.people.clear()
            for name in names:
                count = len(_samples(profiles.get(name)))
                item = QListWidgetItem(f"{name}   ·   {count} обр." if count else name)
                item.setToolTip(f"{name} · образцов голоса {count}")
                item.setData(ROLE, name)
                self.people.addItem(item)
                if name in selection:
                    item.setSelected(True)
            if not self.people.selectedItems() and names:
                self.people.setCurrentRow(0)
        self._filter()
        if selected := self.people.selectedItems():
            self.people.scrollToItem(selected[0])

    def _filter(self):
        needle = self.search.text().strip().casefold()
        with QSignalBlocker(self.people):
            for i in range(self.people.count()):
                item = self.people.item(i)
                hidden = needle not in item.data(ROLE).casefold()
                item.setHidden(hidden)
                if hidden:
                    item.setSelected(False)
        self._show_profile()

    def _show_profile(self):
        names = self.selected()
        self.count.setText(f"Выбрано {len(names)} из {self.people.count()}")
        for button in (self.rename, self.remove):
            button.setEnabled(len(names) == 1)
        for button in (self.copy, self.move):
            button.setEnabled(bool(names))
        self.audio.set_selection(names)
        self.samples.clear()
        self.clear.setEnabled(False)
        self._sample_buttons()
        if len(names) != 1:
            self.person.setText(f"Выбрано участников · {len(names)}" if names else "Выберите участника")
            self.model.setText("Откройте «Запись и совпадения» для сравнения голосов." if names else
                               "Добавьте имя или сохраните голос из записи.")
            return
        name = names[0]
        profile = self.snapshot[1].get(name, {})
        samples = _samples(profile)
        self.person.setText(name)
        self.clear.setEnabled(name in self.snapshot[1])
        if not samples:
            self.model.setText("Нет образцов голоса. Откройте запись и выделите речь участника.")
            return
        model = "WeSpeaker" if profile.get("model") == EMBEDDING_MODEL else "Другая модель · сравнение недоступно"
        self.model.setText(f"{model}   /   Образцов {len(samples)} из {MAX_REFERENCES}")
        details = profile.get("details", {})
        for i, key in enumerate(reversed(samples)):
            info = details.get(key) if isinstance(details, dict) else None
            info = info if isinstance(info, dict) else {}
            ranges = info.get("ranges", [])
            ranges = [(a[0], a[1]) for a in ranges if isinstance(a, (list, tuple)) and len(a) == 2
                      and all(type(t) in (int, float) for t in a) and 0 <= a[0] < a[1] < 86400] if isinstance(ranges, list) else []
            origin = info.get("title") or "Ранний образец"
            stamp = str(info.get("saved", "")).replace("T", " ")
            subtitle = "Нет таймкодов · сохраните голос повторно для прослушивания"
            if ranges:
                seconds = sum(b - a for a, b in ranges)
                subtitle = f"Фрагментов {len(ranges)} · {seconds:.1f} с · с {format_timestamp(ranges[0][0])}"
            kind = info.get("speaker", "Выделение" if info.get("selection") else "")
            title = f"{len(samples)-i}. {origin}  {kind}\n{subtitle}   {stamp}".strip()
            item = QListWidgetItem(title)
            item.setToolTip(title)
            item.setData(ROLE, (key, info, ranges))
            self.samples.addItem(item)
        self.samples.setCurrentRow(0)

    def _sample_buttons(self):
        item = self.samples.currentItem()
        self.inspect.setEnabled(bool(item and item.data(ROLE)[1].get("recording") and item.data(ROLE)[2]))
        self.discard.setEnabled(item is not None)

    def _tab_changed(self, index):
        if index == 0 and self.audio.player:
            self.audio.player.pause()

    def _saved(self, name):
        self.changed = True
        self.search.clear()
        self._reload([name])
        self.status.setText(f"Сохранено · {name}")

    def _edit(self, name, **action):
        try:
            edit_member(self.scope, name, expected=self.snapshot, **action)
            self._saved(action.get("rename", name).strip())
            if action.get("remove"):
                self.status.setText(f"Участник «{name}» удалён из списка.")
        except ERRORS as exc:
            QMessageBox.warning(self, "Участники", str(exc))

    def _add(self):
        text, ok = QInputDialog.getText(self, "Добавить участника", "Имя")
        if ok:
            self._edit(text)

    def _rename(self):
        current, = self.selected()
        name, ok = QInputDialog.getText(self, "Переименовать участника", "Новое имя", text=current)
        if ok:
            self._edit(current, rename=name)

    def _confirm(self, message):
        return QMessageBox.question(self, "Участники и голоса", message,
                                    defaultButton=QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def _remove(self):
        name, = self.selected()
        if self._confirm(f"Удалить участника «{name}» и все его образцы из этой папки?"):
            self._edit(name, remove=True)

    def _clear(self):
        name, = self.selected()
        if self._confirm(f"Удалить все образцы голоса «{name}»? Имя останется в списке."):
            self._edit(name, clear=True)

    def _discard(self):
        name, = self.selected()
        if self._confirm(f"Удалить выбранный образец голоса «{name}»?"):
            self._edit(name, sample=self.samples.currentItem().data(ROLE)[0])

    def _transfer(self, move):
        names = self.selected()
        targets = {p: title for p, title in self.scopes.items() if p != self.scope}
        if not targets:
            self.status.setText("Сначала создайте проект или команду в разделе «Новое задание».")
            return
        title = "Переместить" if move else "Копировать"
        label, ok = QInputDialog.getItem(self, f"{title} участников · {len(names)}",
                                         "Назначение для имён и голосовых профилей", list(targets.values()), 0, False)
        if not ok:
            return
        if move and not self._confirm(f"Переместить из «{self.folder.currentText()}» в «{label}»?\n" + ", ".join(names)):
            return
        try:
            target = next(p for p, text in targets.items() if text == label)
            transfer_members(self.root, self.scope, target, names, move=move, expected=self.snapshot)
            self.changed = True
            self._reload([] if move else names)
            self.status.setText(f"{'Перемещено' if move else 'Скопировано'} в «{label}» · {len(names)}")
        except ERRORS as exc:
            QMessageBox.warning(self, "Участники", str(exc))

    def _listen(self):
        _, info, ranges = self.samples.currentItem().data(ROLE)
        excerpt = ranges[0]
        if len(ranges) > 1:
            choices = [f"{i+1}. {format_timestamp(a)} · {b-a:.2f} с" for i, (a, b) in enumerate(ranges)]
            choice, ok = QInputDialog.getItem(self, "Фрагмент образца", "Прослушать", choices, 0, False)
            if not ok:
                return
            excerpt = ranges[choices.index(choice)]
        try:
            if info.get("external"):
                current = self.audio.source
                if current and not current.job and current.identity() == info["recording"]:
                    path = current.path
                else:
                    path, _ = QFileDialog.getOpenFileName(self, "Выберите исходный файл образца")
                    if not path:
                        return
                sources = [Recording(Path(path), label="Аудиодорожка 1")]
                if sources[0].identity() != info["recording"]:
                    raise ValueError("Выбран другой файл или исходная запись изменилась.")
            else:
                sources = self._find_sources(info)
            self.tabs.setCurrentIndex(1)
            self.audio.open_sources(sources, channel=info.get("channel", ""), track=info.get("track", 1),
                                    excerpt=excerpt)
        except ERRORS as exc:
            QMessageBox.warning(self, "Прослушивание", str(exc))

    def _find_sources(self, info):
        for job in sorted(iter_job_dirs(self.root), key=lambda p: p.name != info.get("title")):
            try:
                if digest(recording_identity(job)) == info.get("recording"):
                    sources = job_recordings(job)
                    if any(s.channel == info.get("channel", "") for s in sources):
                        return sources
            except ERRORS:
                continue
        raise ValueError("В библиотеке нет исходного звонка с нужной аудиодорожкой.")

    def done(self, result):
        self.audio.shutdown()
        super().done(result)


def open_members(parent, scope, job=None, position=0., *, member=None):
    try:
        dialog = MemberDialog(parent, scope, job, position, member=member)
        try:
            dialog.exec()
            return dialog.changed
        finally:
            dialog.deleteLater()
    except ERRORS as exc:
        QMessageBox.warning(parent, "Участники и голоса", str(exc))
        return False
# [SEMANTIC-END] GUI:MEMBERS
