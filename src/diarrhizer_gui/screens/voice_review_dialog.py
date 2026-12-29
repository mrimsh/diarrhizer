"""Listen to proposed speaker corrections before applying them to a single reply."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from diarrhizer.export.turns import format_timestamp
from diarrhizer.pipeline.voice_review import VoiceReview


# [SEMANTIC-BEGIN] GUI:VOICE_REVIEW
# @purpose: Listen to tentative speaker matches and decide per reply
# @description: Explain boundary, acoustic or neighbor evidence. Show the exact text to
#   be reassigned. Offer playback and an editable name.
#   If words cannot be isolated safely, provide a link to the manual editor only.
# @inputs: pending intervals, proposed names and player availability
# @outputs: selected reply and explicit confirmation or request to open the editor
# @sideEffects: Emits playback requests, no writes
# @see: GUI:RESULT_SCREEN, VOICE:WINDOW_REVIEW
class VoiceReviewDialog(QDialog):
    play_requested = Signal(float, float)

    def __init__(self, parent, reviews: list[VoiceReview], can_play: bool):
        super().__init__(parent)
        self.setWindowTitle("Проверить реплики")
        self.setMinimumWidth(480)
        self.reviews = reviews
        self.edit_requested = False
        self.choice = QComboBox()
        for review in reviews:
            hint = review.hint
            self.choice.addItem(f"{format_timestamp(hint['start'])} · {hint['speaker']} → {hint['name']}"
                                f"  ({hint['end'] - hint['start']:.1f} с)")
        self.excerpt = QLabel()
        self.excerpt.setTextFormat(Qt.TextFormat.PlainText)
        self.excerpt.setWordWrap(True)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Имя говорящего")
        self.name.setAccessibleName("Имя для этой реплики")
        self.play = QPushButton("▶ Реплика")
        self.play.setEnabled(can_play)
        self.play.clicked.connect(lambda: self._play(0))
        context = QPushButton("▶ С соседями")
        context.setEnabled(can_play)
        context.clicked.connect(lambda: self._play(5))
        self.edit = QPushButton("Открыть в редакторе")
        self.edit.clicked.connect(self._open_editor)
        self.confirm = QPushButton("Подтвердить и сохранить")
        self.confirm.clicked.connect(self.accept)
        close = QPushButton("Закрыть")
        close.clicked.connect(self.reject)
        layout = QVBoxLayout(self)
        self.reason = QLabel()
        self.reason.setWordWrap(True)
        layout.addWidget(self.reason)
        layout.addWidget(self.choice)
        layout.addWidget(self.excerpt)
        layout.addWidget(self.name)
        for buttons in ((self.play, context, self.edit), (close, self.confirm)):
            row = QHBoxLayout()
            for button in buttons:
                button.setAutoDefault(False)
                row.addWidget(button)
            layout.addLayout(row)
        self.choice.currentIndexChanged.connect(self._show_review)
        self.name.textChanged.connect(self._update_confirm)
        self._show_review()

    @property
    def current(self) -> VoiceReview:
        return self.reviews[self.choice.currentIndex()]

    def _show_review(self):
        review = self.current
        self.reason.setText({
            "neighbors": "По обе стороны звучит один голос. Проверьте, кому принадлежит реплика.",
            "boundary": "Совпадение зависит от границ фрагмента. Прослушайте реплику перед подтверждением.",
            "acoustic": "Голос похож на профиль и на другие реплики в звонке. Проверьте предложенное имя.",
            "alignment": "Голос совпал, но точно привязать его к словам не удалось.",
        }.get(review.hint.get("reason"), "Прослушайте реплику и проверьте предложенное имя."))
        self.excerpt.setText(f"Изменится только эта реплика\n«{review.text}»" if review.text else
                             "Нет точной привязки слов. Прослушайте запись. Если нужно, разделите фразу в редакторе.")
        self.name.setText(review.hint["name"])
        self.name.setEnabled(bool(review.text))
        self.edit.setEnabled(review.row is not None)
        self._update_confirm()

    def _update_confirm(self):
        self.confirm.setEnabled(bool(self.current.text and self.name.text().strip()))

    def _play(self, context):
        hint = self.current.hint
        self.play_requested.emit(max(0, hint["start"] - context), hint["end"] + context)

    def _open_editor(self):
        self.edit_requested = True
        self.accept()
# [SEMANTIC-END] GUI:VOICE_REVIEW
