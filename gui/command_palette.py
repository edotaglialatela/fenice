"""The command palette of the workbench (Ctrl+K): every action, module, case and setting of the open editors, found by typing a part of it.

An entry is (text, detail, function, other words). The words typed are looked for in all three texts, in any order."""
from __future__ import annotations

from typing import Callable

from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QStackedWidget, QTabWidget,
                             QVBoxLayout, QWidget)

Entry = tuple[str, str, Callable[[], None], str]
_MAX_ROWS = 60


def match(entries: list[Entry], typed: str) -> list[Entry]:
    """The entries that hold every word typed; those whose name starts with the text first, then those with all words in the name."""
    text = typed.strip().lower()
    words = text.split()
    ranked = []
    for order, entry in enumerate(entries):
        name, everything = entry[0].lower(), f"{entry[0]} {entry[1]} {entry[3]}".lower()
        if all(word in everything for word in words):
            ranked.append((0 if name.startswith(text) else 1 if all(word in name for word in words) else 2, order, entry))
    return [entry for _, _, entry in sorted(ranked, key=lambda r: r[:2])]


def settings_of(editor: QWidget, place: str, show: Callable[[QWidget], None]) -> list[Entry]:
    """One entry per row of the forms of an editor that is not hidden; choosing it calls `show` with the field."""
    out = []
    for form in editor.findChildren(QFormLayout):
        for row in range(form.rowCount()):
            item = form.itemAt(row, QFormLayout.ItemRole.FieldRole)
            label = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            field = item.widget() if item is not None else None
            if field is None and item is not None and item.layout() is not None and item.layout().count():
                field = item.layout().itemAt(0).widget()   # a field with a button beside it
            head = label.widget() if label is not None else None
            if field is None or not _reachable(field, editor):
                continue
            text = head.text() if isinstance(head, (QLabel, QCheckBox)) else ""
            text = (text or (field.text() if isinstance(field, QCheckBox) else "")).strip().rstrip(":")
            if text:
                value = field.itemText(field.currentIndex()) if isinstance(field, QComboBox) else field.text() if isinstance(field, QLineEdit) else ""
                choices = " ".join(field.itemText(i) for i in range(field.count())) if isinstance(field, QComboBox) else ""
                out.append((text, f"{value + ', ' if value else ''}setting of {place}", lambda f=field: show(f), choices))
    return out


def _reachable(field: QWidget, editor: QWidget) -> bool:
    """False if the field, or a part of the form it is in, is hidden (a page behind another tab is not hidden)."""
    w = field
    while w is not None and w is not editor:
        stack = w.parentWidget()
        if isinstance(stack, QStackedWidget) and isinstance(stack.parentWidget(), QTabWidget):
            tabs = stack.parentWidget()
            if not tabs.isTabVisible(tabs.indexOf(w)):
                return False
        elif w.isHidden():
            return False
        w = stack
    return True


class CommandPalette(QDialog):
    def __init__(self, entries: list[Entry], parent=None):
        super().__init__(parent, Qt.WindowType.Popup)
        self.entries = entries
        self.setObjectName("commandPalette")
        self.edit = QLineEdit()
        self.edit.setPlaceholderText("Type an action, a case, a module or a setting")
        self.edit.setClearButtonEnabled(True)
        self.list = QListWidget()
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.addWidget(self.edit)
        lay.addWidget(self.list, 1)
        self.edit.textChanged.connect(self._filter)
        self.edit.returnPressed.connect(self.run_current)
        self.edit.installEventFilter(self)
        self.list.itemClicked.connect(lambda _: self.run_current())
        self.resize(620, 440)
        self._filter("")

    def _filter(self, typed: str) -> None:
        self.found = match(self.entries, typed)[:_MAX_ROWS]
        self.list.clear()
        for name, detail, *_ in self.found:
            self.list.addItem(QListWidgetItem(f"{name}    \u2014  {detail}" if detail else name))
        if not self.found:
            self.list.addItem(QListWidgetItem("Nothing has these words in its name."))
        self.list.setCurrentRow(0 if self.found else -1)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.edit and event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            row = self.list.currentRow() + (1 if event.key() == Qt.Key.Key_Down else -1)
            if self.found:
                self.list.setCurrentRow(max(0, min(row, self.list.count() - 1)))
            return True
        return super().eventFilter(watched, event)

    def run_current(self) -> None:
        row = self.list.currentRow()
        if 0 <= row < len(self.found):
            self.accept()
            self.found[row][2]()
