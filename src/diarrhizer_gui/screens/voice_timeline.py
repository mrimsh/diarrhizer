"""Time-aligned voice matches, playhead and a draggable audio selection."""

from math import sqrt

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QToolTip, QWidget

from diarrhizer.adapters.ffmpeg import ENVELOPE_RATE
from diarrhizer.export.turns import format_timestamp
from diarrhizer.voice_profiles import MIN_SIMILARITY

COLORS = ("#147b73", "#4262ba", "#ae5718", "#9455ba", "#a33763", "#197493")


# [SEMANTIC-BEGIN] GUI:VOICE_TIMELINE
# @purpose: Let a listener compare per-participant voice scores and select an exact audio interval
# @description: Each row uses the same time transform. Strong winners are solid, remaining
#   similarities are shaded. A shared amplitude envelope helps select speech before analysis.
#   Selection and zoom never mutate the underlying evidence.
# @inputs: duration, position, selection, participant names and scored intervals in seconds
# @outputs: seek, selected interval, playback and viewport signals
# @see: VOICE:TIMELINE, GUI:VOICE_RECORDING
class VoiceTimeline(QWidget):
    seek = Signal(float)
    selected = Signal(float, float)
    listen = Signal(float, float)
    viewport_changed = Signal()
    left = 132
    top = 110
    row = 40

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setAccessibleName("Совпадения голосов на шкале времени")
        self.duration = self.position = self.offset = self.span = 0.0
        self.bounds = (0.0, 0.0)
        self.anchor = None
        self.names = []
        self.frames = []
        self.envelope = []
        self._peak_view = None
        self._peaks = []
        self.setMinimumHeight(156)

    def reset(self, duration):
        self.duration = self.span = max(0., duration)
        self._peak_view = None
        self.envelope = []
        self.offset = self.position = 0.
        self.bounds = (0., min(6., duration))
        self.anchor = None
        self.show_scores([], [])
        self.viewport_changed.emit()

    def show_scores(self, names, frames):
        self.names, self.frames = list(names), frames
        self.setMinimumHeight(self.top + self.row * max(1, len(self.names)) + 6)
        self.update()

    @property
    def plot_width(self):
        return max(1, self.width() - self.left - 18)

    def at(self, x):
        return self.offset + self.span * min(1., max(0., (x - self.left) / self.plot_width))

    def x(self, t):
        return self.left + self.plot_width * (t - self.offset) / max(0.001, self.span)

    def zoom(self, factor, center=None):
        if not self.duration:
            return
        if center is None:
            center = sum(self.bounds) / 2
        self.span = min(self.duration, max(3., self.span * factor))
        self.offset = min(self.duration - self.span, max(0., center - self.span / 2))
        self.viewport_changed.emit()
        self.update()

    def _waveform(self):
        # Position updates can repaint the same multi-hour recording many times per second.
        view = (id(self.envelope), self.offset, self.span, self.plot_width)
        if self._peak_view != view:
            self._peaks = []
            for x in range(self.left, self.left + self.plot_width):
                start = int(self.at(x) * ENVELOPE_RATE)
                stop = max(start + 1, int(self.at(x + 1) * ENVELOPE_RATE))
                peak = max(self.envelope[start:stop], default=0.)
                self._peaks.append(round(28 * sqrt(min(1., max(0., peak * 7)))))
            self._peak_view = view
        return self._peaks

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#f6f8fb"))
        p.setPen(QColor("#40526b"))
        p.drawText(12, 26, "Время")
        if not self.span:
            p.drawText(self.left, 26, "Выберите запись")
            p.end()
            return
        count = max(1, self.plot_width // 100)
        for tick in range(count + 1):
            t = self.offset + self.span * tick / count
            x = round(self.x(t))
            p.setPen(QColor("#546881"))
            stamp = format_timestamp(t)
            dx = p.fontMetrics().horizontalAdvance(stamp)
            p.drawText(x - round(dx * tick / count), 26, stamp)
            p.setPen(QColor("#d9e1eb"))
            p.drawLine(x, 32, x, self.height() - 6)
        p.setPen(QColor("#40526b"))
        p.drawText(12, 73, "Запись")
        p.setPen(QColor("#8599b3"))
        p.drawLine(self.left, 68, self.left + self.plot_width, 68)
        if self.envelope:
            p.setPen(QColor("#546e93"))
            for x, size in enumerate(self._waveform(), self.left):
                p.drawLine(x, 68 - size, x, 68 + size)
        for i, name in enumerate(self.names):
            y = self.top + self.row * i
            if y + 30 < event.rect().top() or y > event.rect().bottom():
                continue
            color = QColor(COLORS[i % len(COLORS)])
            p.fillRect(10, y + 4, 4, 21, color)
            p.setPen(QColor("#1d3248"))
            p.drawText(21, y + 19, p.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, self.left - 28))
            p.fillRect(self.left, y, self.plot_width, 30, QColor("#e5ebf2"))
            for a, b, scores, winner in self.frames:
                value = scores.get(name)
                if value is None or b <= self.offset or a >= self.offset + self.span:
                    continue
                l = self.x(max(a, self.offset))
                width = max(1., self.x(min(b, self.offset + self.span)) - l)
                color.setAlphaF(1. if name == winner else max(0., min(.55, (value - .25) / MIN_SIMILARITY)))
                p.fillRect(QRectF(l, y, width, 30), color)
                if width > 54:
                    p.setPen(QColor("white") if name == winner else QColor("#1d3248"))
                    p.drawText(QRectF(l, y, width, 30), Qt.AlignmentFlag.AlignCenter, f"{value:.2f}")
        if not self.names:
            p.drawText(self.left + 8, self.top + 21, "Выделите речь мышью или нажмите «Сравнить голоса»")
        p.setClipRect(self.left, 30, self.plot_width + 1, self.height())
        a, b = self.bounds
        p.fillRect(QRectF(self.x(a), 32, self.x(b) - self.x(a), self.height() - 38), QColor(245, 173, 35, 46))
        for t, color in [(a, "#c18313"), (b, "#c18313"), (self.position, "#cf3657")]:
            p.setPen(QPen(QColor(color), 2))
            p.drawLine(round(self.x(t)), 32, round(self.x(t)), self.height() - 6)
        p.end()

    def _frame(self, time):
        return next((f for f in self.frames if f[0] <= time < f[1]), None)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.span and event.position().x() >= self.left:
            self.anchor = self.at(event.position().x())

    def mouseMoveEvent(self, event):
        t = self.at(event.position().x())
        if self.anchor is not None:
            self.selected.emit(min(t, self.anchor), max(t, self.anchor))
            return
        if event.position().x() < self.left:
            return
        frame = self._frame(t)
        text = format_timestamp(t)
        if frame:
            text = f"{format_timestamp(frame[0])} – {format_timestamp(frame[1])}"
            for name in self.names:
                value = frame[2].get(name)
                if value is not None:
                    text += f"\n{'✓ ' if frame[3] == name else ''}{name}   {value:.3f}"
        QToolTip.showText(event.globalPosition().toPoint(), text, self)

    def mouseReleaseEvent(self, event):
        if self.anchor is None:
            return
        start, self.anchor = self.anchor, None
        end = self.at(event.position().x())
        if abs(start - end) < .001:
            self.seek.emit(start)
        else:
            self.selected.emit(min(start, end), max(start, end))

    def mouseDoubleClickEvent(self, event):
        if event.position().x() >= self.left and (frame := self._frame(self.at(event.position().x()))):
            self.anchor = None
            self.selected.emit(frame[0], frame[1])
            self.listen.emit(frame[0], frame[1])
# [SEMANTIC-END] GUI:VOICE_TIMELINE
