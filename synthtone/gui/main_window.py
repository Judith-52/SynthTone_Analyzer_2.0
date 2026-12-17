from __future__ import annotations

from pathlib import Path
import json

from PySide6.QtCore import Qt, QUrl, QRectF, QPointF
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSplitter,
    QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from synthtone.gui.workers import AnalysisWorker
from synthtone.sessions.session_manager import AnalysisSession

try:
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
    MULTIMEDIA_AVAILABLE = True
except ImportError:
    MULTIMEDIA_AVAILABLE = False


STYLE = '''
QMainWindow, QWidget {background: #131922; color: #e9eff5; font-family: "Malgun Gothic", "Segoe UI"; font-size: 12px;}
QGroupBox {border: 1px solid #32404e; border-radius: 9px; margin-top: 12px; padding: 13px; font-weight: bold;}
QGroupBox::title {subcontrol-origin: margin; left: 12px; padding: 0 5px; color: #e7f6f2;}
QPushButton {background: #273b4a; border: 1px solid #385569; border-radius: 7px; padding: 9px 13px; color: #f1f6fc;}
QPushButton:hover {background: #36576a;}
QPushButton:disabled {background: #202834; color: #70808c; border-color: #303943;}
QPushButton#primary {background: #168a81; border-color: #26ada3; font-weight: bold;}
QPushButton#primary:hover {background: #1b9e91;}
QPlainTextEdit, QTableWidget, QDoubleSpinBox, QComboBox {background: #1d2833; border: 1px solid #354656; border-radius: 6px; padding: 4px;}
QHeaderView::section {background: #243340; color: #eff7ff; padding: 7px; border: 0;}
QProgressBar {border: 0; border-radius: 5px; background: #2a3845; height: 14px; text-align: center;}
QProgressBar::chunk {background: #24a79b; border-radius: 5px;}
QScrollArea {border: 0;}
'''


def label(text, *, muted=False, wordwrap=False):
    out = QLabel(text)
    out.setWordWrap(wordwrap)
    if muted:
        out.setStyleSheet('color:#9db0bf;')
    return out


def panel(title: str):
    w = QGroupBox(title)
    w.setLayout(QVBoxLayout())
    return w


class ScoreTrend(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.scores: list[float] = []
        self.setMinimumHeight(145)

    def set_scores(self, scores):
        self.scores = [float(x) for x in scores if x is not None]
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(35, 12, max(40, self.width()-52), max(40, self.height()-34))
        p.setPen(QPen(QColor('#425363'), 1))
        p.drawLine(QPointF(rect.left(), rect.bottom()), QPointF(rect.right(), rect.bottom()))
        p.drawLine(QPointF(rect.left(), rect.top()), QPointF(rect.left(), rect.bottom()))
        if not self.scores:
            p.setPen(QColor('#a0afbb'))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, '비교 결과가 쌓이면 이곳에 변화가 표시됩니다.')
            return
        pts = []
        for idx, value in enumerate(self.scores):
            x = rect.left()+ (rect.width()*idx/max(1, len(self.scores)-1))
            y = rect.bottom()- rect.height()*max(0, min(100, value))/100
            pts.append((x, y))
        p.setPen(QPen(QColor('#2dc9b5'), 2.5))
        for a,b in zip(pts,pts[1:]):
            p.drawLine(QPointF(*a), QPointF(*b))
        p.setBrush(QColor('#2dc9b5'))
        for i,(x,y) in enumerate(pts):
            p.drawEllipse(QRectF(x-3.5, y-3.5, 7, 7))
            p.setPen(QColor('#c1d6e1'))
            p.drawText(QRectF(x-20, max(0,y-22), 40, 16), Qt.AlignmentFlag.AlignCenter, f'{self.scores[i]:.1f}')
            p.setPen(QPen(QColor('#2dc9b5'), 2.5))
        p.end()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('SynthTone Analyzer')
        self.setMinimumSize(950, 760)
        self.resize(1080, 840)
        self.setStyleSheet(STYLE)
        self.session: AnalysisSession | None = None
        self.reference_path: str = ''
        self.candidate_path: str = ''
        self.worker: AnalysisWorker | None = None
        self.media = None
        if MULTIMEDIA_AVAILABLE:
            self.media = QMediaPlayer(self)
            self.audio_output = QAudioOutput(self)
            self.media.setAudioOutput(self.audio_output)
            self.audio_output.setVolume(0.7)
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setSpacing(12)
        header = QHBoxLayout()
        heading = label('SynthTone Analyzer')
        heading.setStyleSheet('font-size:24px; font-weight:bold; color:#eaf9f6;')
        header.addWidget(heading)
        header.addStretch()
        self.save_button = QPushButton('세션 JSON 저장')
        self.save_button.clicked.connect(self.save_session)
        header.addWidget(self.save_button)
        self.load_button = QPushButton('세션 불러오기')
        self.load_button.clicked.connect(self.load_session)
        header.addWidget(self.load_button)
        self.new_button = QPushButton('새 분석 시작')
        self.new_button.clicked.connect(self.new_session)
        header.addWidget(self.new_button)
        outer.addLayout(header)
        self.step_label = label('STEP 1 / 3  ·  원본 음원을 선택하세요', muted=True)
        outer.addWidget(self.step_label)
        self.stack = QStackedWidget()
        outer.addWidget(self.stack, 1)
        self._create_reference_page()
        self._create_candidate_page()
        self._create_results_page()
        self.status_label = label('준비됨', muted=True)
        outer.addWidget(self.status_label)
        self._update_controls()

    def _scrolled_page(self):
        page = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        layout = QVBoxLayout(page)
        layout.setSpacing(12)
        self.stack.addWidget(scroll)
        return layout

    def _create_reference_page(self):
        layout = self._scrolled_page()
        box = panel('STEP 1 · 재현하려는 원본 WAV 선택 및 분석')
        layout.addWidget(box)
        row = QHBoxLayout()
        self.ref_label = label('파일을 선택하지 않았습니다.', wordwrap=True)
        row.addWidget(self.ref_label, 1)
        choose = QPushButton('원본 WAV 선택')
        choose.clicked.connect(self.pick_reference)
        row.addWidget(choose)
        self.ref_play = QPushButton('▶ 재생')
        self.ref_play.clicked.connect(lambda: self.play(self.reference_path))
        row.addWidget(self.ref_play)
        box.layout().addLayout(row)
        self.analyze_btn = QPushButton('원본 분석 시작')
        self.analyze_btn.setObjectName('primary')
        self.analyze_btn.clicked.connect(self.analyze_reference)
        box.layout().addWidget(self.analyze_btn)
        info = panel('분류 및 초기 제작 가이드')
        layout.addWidget(info)
        self.reference_result = QPlainTextEdit()
        self.reference_result.setReadOnly(True)
        self.reference_result.setPlaceholderText('원본을 분석하면 타입·파형 추정과 초기 제작 가이드가 여기에 표시됩니다.')
        self.reference_result.setMinimumHeight(190)
        info.layout().addWidget(self.reference_result)
        self.to_candidate = QPushButton('제작 음원 비교로 이동  →')
        self.to_candidate.setObjectName('primary')
        self.to_candidate.clicked.connect(lambda: self.navigate(1))
        layout.addWidget(self.to_candidate)
        layout.addStretch()

    def _create_candidate_page(self):
        layout = self._scrolled_page()
        box = panel('STEP 2 · 제작한 WAV 선택 / 동일한 원본과 비교')
        layout.addWidget(box)
        self.locked_ref = label('원본: 없음', wordwrap=True)
        box.layout().addWidget(self.locked_ref)
        row = QHBoxLayout()
        self.cand_label = label('제작 음원을 선택하지 않았습니다.', wordwrap=True)
        row.addWidget(self.cand_label, 1)
        choose = QPushButton('제작 WAV 선택')
        choose.clicked.connect(self.pick_candidate)
        row.addWidget(choose)
        self.cand_play = QPushButton('▶ 재생')
        self.cand_play.clicked.connect(lambda: self.play(self.candidate_path))
        row.addWidget(self.cand_play)
        box.layout().addLayout(row)
        opts = panel('고급 비교 조건 (모르면 비워두세요)')
        layout.addWidget(opts)
        form = QFormLayout()
        opts.layout().addLayout(form)
        self.use_pitch = QCheckBox('두 파일의 기본주파수(Hz)를 정확히 알고 있음')
        self.fundamental = QDoubleSpinBox()
        self.fundamental.setRange(20, 5000)
        self.fundamental.setValue(220)
        self.fundamental.setDecimals(2)
        self.fundamental.setEnabled(False)
        self.use_pitch.toggled.connect(self.fundamental.setEnabled)
        form.addRow(self.use_pitch, self.fundamental)
        self.use_noteoff = QCheckBox('두 파일의 Note Off 시점을 알고 있음')
        self.note_off_ref = QDoubleSpinBox()
        self.note_off_cand = QDoubleSpinBox()
        for widget in (self.note_off_ref, self.note_off_cand):
            widget.setRange(0, 600)
            widget.setDecimals(3)
            widget.setSuffix(' 초')
            widget.setValue(1.5)
            widget.setEnabled(False)
            self.use_noteoff.toggled.connect(widget.setEnabled)
        form.addRow(self.use_noteoff, label('무음 제거 후 시작 시점 기준 초', muted=True))
        form.addRow('원본 Note Off', self.note_off_ref)
        form.addRow('제작 Note Off', self.note_off_cand)
        opts.layout().addWidget(label('같은 MIDI 음높이·노트 길이·벨로시티로 WAV를 출력하는 것이 가장 중요합니다.', muted=True, wordwrap=True))
        self.compare_btn = QPushButton('정밀 비교 및 수정 가이드 생성')
        self.compare_btn.setObjectName('primary')
        self.compare_btn.clicked.connect(self.run_comparison)
        layout.addWidget(self.compare_btn)
        back = QPushButton('← 원본 분석으로 돌아가기')
        back.clicked.connect(lambda: self.navigate(0))
        layout.addWidget(back)
        layout.addStretch()

    def _create_results_page(self):
        layout = self._scrolled_page()
        top = panel('STEP 3 · 원본 대비 결과')
        layout.addWidget(top)
        self.overall = label('비교 결과 없음')
        self.overall.setStyleSheet('font-size:22px;font-weight:bold;color:#56dccf;')
        top.layout().addWidget(self.overall)
        self.score_note = label('점수는 학습된 청감 유사도가 아닌 실험적 음향 진단 점수입니다.', muted=True)
        top.layout().addWidget(self.score_note)
        self.bars: dict[str,QProgressBar] = {}
        for key, txt in [('spectral_shape','스펙트럼'),('envelope','엔벨로프'),('brightness','밝기'),('texture','질감'),('level','레벨')]:
            r = QHBoxLayout()
            r.addWidget(label(txt), 0)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setFormat('%v / 100')
            r.addWidget(bar, 1)
            top.layout().addLayout(r)
            self.bars[key] = bar
        guide = panel('수정 가이드 · 우선순위 순')
        layout.addWidget(guide)
        self.guidance = QPlainTextEdit()
        self.guidance.setReadOnly(True)
        self.guidance.setMinimumHeight(250)
        guide.layout().addWidget(self.guidance)
        history_box = panel('제작 시도 이력 · 모든 시도는 최초 원본과 비교')
        layout.addWidget(history_box)
        self.history_table = QTableWidget(0, 4)
        self.history_table.setHorizontalHeaderLabels(['시도', '파일명', '진단 점수', '상태'])
        self.history_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.history_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.history_table.cellClicked.connect(self.select_history_row)
        self.history_table.setMinimumHeight(120)
        history_box.layout().addWidget(self.history_table)
        self.trend = ScoreTrend()
        history_box.layout().addWidget(self.trend)
        buttons = QHBoxLayout()
        self.retry_btn = QPushButton('수정 음원 재업로드 / 재분석')
        self.retry_btn.setObjectName('primary')
        self.retry_btn.clicked.connect(self.retry)
        buttons.addWidget(self.retry_btn)
        self.finish_btn = QPushButton('분석 종료')
        self.finish_btn.clicked.connect(self.finish_session)
        buttons.addWidget(self.finish_btn)
        layout.addLayout(buttons)
        layout.addWidget(label('종료 후에도 세션 JSON을 저장할 수 있습니다. 녹음 파일 자체는 JSON에 포함되지 않습니다.', muted=True, wordwrap=True))

    def navigate(self, idx):
        self.stack.setCurrentIndex(idx)
        self.step_label.setText(['STEP 1 / 3  ·  원본 분석', 'STEP 2 / 3  ·  제작 음원 비교',
                                'STEP 3 / 3  ·  결과 및 수정 이력'][idx])

    def pick_reference(self):
        if self.session:
            QMessageBox.information(self, '원본 고정', '원본은 분석 세션 동안 고정됩니다. 새 분석 시작을 눌러 변경하세요.')
            return
        path, _ = QFileDialog.getOpenFileName(self, '원본 WAV 선택', '', 'Wave audio (*.wav)')
        if path:
            self.reference_path = str(Path(path).resolve())
            self.ref_label.setText(self.reference_path)
            self._update_controls()

    def pick_candidate(self):
        if not self.session or self.session.status != 'active':
            return
        path, _ = QFileDialog.getOpenFileName(self, '제작 WAV 선택', '', 'Wave audio (*.wav)')
        if path:
            self.candidate_path = str(Path(path).resolve())
            self.cand_label.setText(self.candidate_path)
            self._update_controls()

    def _start_worker(self, task):
        if self.worker and self.worker.isRunning():
            return
        self.worker = AnalysisWorker(task, self.reference_path, self.candidate_path or None,
                                     self.note_off_ref.value() if self.use_noteoff.isChecked() else None,
                                     self.note_off_cand.value() if self.use_noteoff.isChecked() else None,
                                     self.fundamental.value() if self.use_pitch.isChecked() else None,
                                     parent=self)
        self.worker.succeeded.connect(lambda result: self._worker_success(task, result))
        self.worker.failed.connect(self._worker_failure)
        self.worker.finished.connect(self._worker_finished)
        self._update_controls(busy=True)
        self.status_label.setText('분석 중… 대용량 파일은 시간이 걸릴 수 있습니다.')
        self.worker.start()

    def analyze_reference(self):
        if not self.reference_path or self.session:
            return
        self._start_worker('reference')

    def run_comparison(self):
        if not self.session or self.session.status != 'active' or not self.candidate_path:
            return
        if self.candidate_path == self.reference_path:
            QMessageBox.warning(self, '파일 선택 오류', '원본과 다른 제작 WAV 파일을 선택하세요.')
            return
        self._start_worker('compare')

    def _worker_success(self, task, result):
        try:
            if task == 'reference':
                self.session = AnalysisSession(self.reference_path, result)
                c = result['classification']
                summary = result['audio']['summary']
                self.reference_result.setPlainText(
                    f"신디 타입 추정: {c['synth_type'].upper()} (모델 확률 {c['synth_type_confidence']:.1%})\n"
                    f"오실레이터 파형 추정: {c['waveform'].upper()} (모델 확률 {c['waveform_confidence']:.1%})\n\n"
                    f"Spectral Centroid: {summary['centroid']:.1f} Hz\n"
                    f"Spectral Rolloff: {summary['rolloff']:.1f} Hz\n"
                    f"RMS: {summary['rms']:.5f}\n\n"
                    f"초기 제작 가이드\n{result['initial_guide']}\n\n{result['interpretation']}")
                self.locked_ref.setText('고정 원본: ' + self.reference_path)
                self.navigate(1)
            else:
                self.session.add_attempt(self.candidate_path, result)
                self._show_attempt(self.session.attempts[-1], len(self.session.attempts))
                self._render_history()
                self.navigate(2)
            self.status_label.setText('분석 완료')
        except Exception as exc:
            self._worker_failure(f'{type(exc).__name__}: {exc}')

    def _worker_failure(self, message):
        self.status_label.setText('분석 실패 · 파일 및 환경을 확인하세요.')
        QMessageBox.critical(self, '분석 오류', message)

    def _worker_finished(self):
        self._update_controls()
        if self.worker:
            self.worker.deleteLater()
            self.worker = None

    def _show_attempt(self, attempt, index):
        result = attempt.result
        diagnostics = result.get('diagnostic_scores', {})
        score = diagnostics.get('overall')
        self.overall.setText(f'{index}차 제작 · 종합 진단 점수 {score:.2f} / 100' if isinstance(score, (int,float)) else f'{index}차 제작')
        for name, bar in self.bars.items():
            bar.setValue(round(diagnostics.get('domains', {}).get(name, 0)))
        lines = []
        for rank,item in enumerate(result.get('prioritized_recommendations', []), 1):
            lines.extend([f"{rank}. [{item.get('domain','')} | 우선순위 {item.get('priority_score',0)} | 근거 {item.get('confidence','')}]",
                          f"관찰: {item.get('observation','')}", f"권장: {item.get('action','')}",
                          f"주의: {item.get('caution','')}", ''])
        warns = result.get('warnings', [])
        if warns:
            lines.extend(['--- 비교 조건 및 해석 주의 ---', *['• '+s for s in warns]])
        self.guidance.setPlainText('\n'.join(lines))

    def _render_history(self):
        if not self.session:
            return
        self.history_table.setRowCount(len(self.session.attempts))
        for idx, attempt in enumerate(self.session.attempts):
            vals = [str(idx+1), Path(attempt.file).name,
                    f'{attempt.score:.2f}' if attempt.score is not None else 'N/A',
                    '완료']
            for col,val in enumerate(vals):
                cell = QTableWidgetItem(val)
                self.history_table.setItem(idx,col,cell)
        self.trend.set_scores([attempt.score for attempt in self.session.attempts])
        if self.session.attempts:
            self.history_table.selectRow(len(self.session.attempts)-1)

    def select_history_row(self, row, column):
        if self.session and 0 <= row < len(self.session.attempts):
            self._show_attempt(self.session.attempts[row], row+1)

    def retry(self):
        if not self.session or self.session.status != 'active':
            return
        self.candidate_path = ''
        self.cand_label.setText('새 제작 WAV를 선택하세요.')
        self.navigate(1)
        self._update_controls()

    def finish_session(self):
        if not self.session or self.session.status != 'active':
            return
        self.session.finish()
        self.status_label.setText('분석 종료 · JSON을 저장하거나 새 분석을 시작하세요.')
        self._update_controls()

    def new_session(self):
        if self.worker and self.worker.isRunning():
            return
        if self.session and (self.session.attempts or self.session.status == 'active'):
            answer = QMessageBox.question(self, '새 분석 시작',
                      '현재 세션은 자동 저장되지 않습니다. 저장하지 않고 새 분석을 시작할까요?')
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.session = None
        self.reference_path = ''
        self.candidate_path = ''
        self.ref_label.setText('파일을 선택하지 않았습니다.')
        self.cand_label.setText('제작 음원을 선택하지 않았습니다.')
        self.locked_ref.setText('원본: 없음')
        self.reference_result.clear()
        self.guidance.clear()
        self.overall.setText('비교 결과 없음')
        self.history_table.setRowCount(0)
        self.trend.set_scores([])
        for b in self.bars.values(): b.setValue(0)
        self.navigate(0)
        self.status_label.setText('새 세션 준비됨')
        self._update_controls()

    def save_session(self):
        if not self.session:
            QMessageBox.information(self, '저장 불가', '먼저 원본 음원을 분석하세요.')
            return
        path, _ = QFileDialog.getSaveFileName(self, '세션 저장', 'synthtone_session.json', 'JSON (*.json)')
        if path:
            try:
                saved = self.session.save(path)
                self.status_label.setText('세션 저장: ' + str(saved))
            except Exception as exc:
                QMessageBox.critical(self, '저장 실패', str(exc))

    def load_session(self):
        if self.worker and self.worker.isRunning():
            return
        if self.session:
            ans = QMessageBox.question(self, '세션 불러오기', '현재 세션을 대체할까요? 저장되지 않은 데이터는 사라집니다.')
            if ans != QMessageBox.StandardButton.Yes:
                return
        path, _ = QFileDialog.getOpenFileName(self, '세션 불러오기', '', 'JSON (*.json)')
        if not path: return
        try:
            session = AnalysisSession.load(path)
            self.session = session
            self.reference_path = session.reference_file
            self.candidate_path = ''
            self.ref_label.setText(self.reference_path)
            self.locked_ref.setText('고정 원본: ' + self.reference_path)
            self.reference_result.setPlainText(json.dumps(session.reference_result, indent=2, ensure_ascii=False))
            self._render_history()
            if session.attempts:
                self._show_attempt(session.attempts[-1], len(session.attempts))
                self.navigate(2)
            else:
                self.navigate(1)
            self.status_label.setText('불러오기 완료 · 오디오 파일 경로가 유효한지 확인하세요.')
            self._update_controls()
        except Exception as exc:
            QMessageBox.critical(self, '불러오기 실패', str(exc))

    def play(self, path):
        if not path or not Path(path).is_file():
            QMessageBox.warning(self, '재생 불가', '재생할 WAV를 먼저 선택하세요. 세션 복원 시 파일 경로도 확인하세요.')
            return
        if not self.media:
            QMessageBox.warning(self, '재생 불가', '이 환경에서는 Qt Multimedia가 제공되지 않습니다.')
            return
        self.media.stop()
        self.media.setSource(QUrl.fromLocalFile(path))
        self.media.play()

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, '분석 중', '분석 작업이 완료된 후 창을 닫아 주세요.')
            event.ignore()
            return
        super().closeEvent(event)

    def _update_controls(self, busy=False):
        active = bool(self.session and self.session.status == 'active')
        self.analyze_btn.setEnabled(not busy and self.session is None and bool(self.reference_path))
        self.to_candidate.setEnabled(not busy and active)
        self.compare_btn.setEnabled(not busy and active and bool(self.candidate_path))
        self.retry_btn.setEnabled(not busy and active)
        self.finish_btn.setEnabled(not busy and active)
        self.save_button.setEnabled(not busy and self.session is not None)
        self.load_button.setEnabled(not busy)
        self.new_button.setEnabled(not busy)
        self.ref_play.setEnabled(not busy and bool(self.reference_path))
        self.cand_play.setEnabled(not busy and bool(self.candidate_path))


def main():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
