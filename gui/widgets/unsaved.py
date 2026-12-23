"""設定頁及角色編輯器共用的未儲存確認。"""

from PySide6.QtWidgets import QMessageBox, QWidget


def ask_unsaved(parent: QWidget, message: str, detail: str, save_label: str) -> str:
    box = QMessageBox(QMessageBox.Icon.Warning, "尚未儲存", message, parent=parent)
    box.setInformativeText(detail)
    save = box.addButton(save_label, QMessageBox.ButtonRole.AcceptRole)
    discard = box.addButton("放棄修改", QMessageBox.ButtonRole.DestructiveRole)
    box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(save)
    box.exec()
    clicked = box.clickedButton()
    if clicked is save:
        return "save"
    return "discard" if clicked is discard else "cancel"
