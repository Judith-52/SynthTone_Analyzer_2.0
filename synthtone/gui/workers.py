from PySide6.QtCore import QThread, Signal
from synthtone.sessions.workflow import analyze_reference, compare_attempt


class AnalysisWorker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, task: str, reference: str, candidate: str | None = None,
                 note_off_ref: float | None = None, note_off_cand: float | None = None,
                 fundamental_hz: float | None = None, parent=None):
        super().__init__(parent)
        self.task, self.reference, self.candidate = task, reference, candidate
        self.note_off_ref, self.note_off_cand = note_off_ref, note_off_cand
        self.fundamental_hz = fundamental_hz

    def run(self):
        try:
            if self.task == 'reference':
                result = analyze_reference(self.reference)
            elif self.task == 'compare' and self.candidate:
                result = compare_attempt(self.reference, self.candidate,
                                         reference_note_off=self.note_off_ref,
                                         candidate_note_off=self.note_off_cand,
                                         fundamental_hz=self.fundamental_hz)
            else:
                raise ValueError('Unknown analysis task')
        except Exception as exc:
            self.failed.emit(f'{type(exc).__name__}: {exc}')
        else:
            self.succeeded.emit(result)
