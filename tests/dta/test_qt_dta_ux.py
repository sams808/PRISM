"""The 2.10 usability rework of the Thermal workspace.

What is pinned here is behaviour a user relies on, not pixels:

  * Easy / Advanced only shows or hides; it never changes a value, and a
    hidden setting that is acting is announced in Easy mode;
  * the mouse wheel never edits a field;
  * "Select on plot" gives the same Tg as typing the same window;
  * the headline repeats the selected method's number from the result text;
  * no control is clipped, in either mode, on any tab;
  * tables copy as TSV, the bare page explains its next step, and a dropped
    file is opened;
  * the panel is as wide as its content needs with the fonts in use, wrapped
    notes get the height of their text, and a long entry in a list neither
    widens the panel nor is cut in the opened list;
  * the Kinetics checks are one counted line, the list one click away.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent, QWheelEvent
from PySide6.QtWidgets import (QAbstractButton, QComboBox, QLabel, QLineEdit,
                               QScrollArea, QWidget)

from core.qt_shell import _load_spectrum_from_path
from dta.qt_dta import DTA_SETTINGS_ADVANCED, DtaWorkspace


def _record(path, rec_id=None):
    sp = _load_spectrum_from_path(str(path))
    rec = {"title": sp.title, "path": sp.path, "df": sp.df, "meta": sp.meta}
    if rec_id:
        rec["id"] = rec_id
    return rec


def _workspace(qtbot, path=None, *, size=(1280, 800)):
    widget = DtaWorkspace(records=[] if path is None else [_record(path, "r1")])
    qtbot.addWidget(widget)
    widget.resize(*size)
    widget.show()
    qtbot.waitExposed(widget)
    qtbot.wait(20)
    return widget


def _controls(widget):
    """Buttons, combos and fields of the page (PySide6's findChildren takes
    one type, not a tuple)."""
    return [c for c in widget.findChildren(QWidget)
            if isinstance(c, (QAbstractButton, QComboBox, QLineEdit))]


def _number(text, label):
    m = re.search(label + r":\s*([-\d.]+)", text)
    return float(m.group(1)) if m else float("nan")


# ---------------------------------------------------------------------------
# Easy / Advanced
# ---------------------------------------------------------------------------
def test_easy_is_the_default_and_hides_only(qtbot, dta_example_path):
    w = _workspace(qtbot, dta_example_path)
    assert not w.advanced
    assert not w.x_combo.isVisible() and not w.seg_window_edit.isVisibleTo(w)
    before = (w.x_combo.currentText(), w.dy_combo.currentText(),
              w.xmin_edit.text(), w.xmax_edit.text(), w.seg_window_edit.text())
    w.set_advanced(True)
    qtbot.wait(10)
    assert w.x_combo.isVisible()
    w.set_advanced(False)
    after = (w.x_combo.currentText(), w.dy_combo.currentText(),
             w.xmin_edit.text(), w.xmax_edit.text(), w.seg_window_edit.text())
    assert before == after


def test_the_switch_is_remembered(qtbot, dta_example_path):
    w = _workspace(qtbot, dta_example_path)
    w.advanced_check.setChecked(True)
    from core.app_settings import app_settings
    assert app_settings().value(DTA_SETTINGS_ADVANCED, False, type=bool) is True
    w2 = _workspace(qtbot, dta_example_path)
    assert w2.advanced


def test_a_hidden_setting_that_acts_is_announced_in_easy_mode(qtbot, dta_example_path):
    w = _workspace(qtbot, dta_example_path)
    assert not w.easy_note_label.isVisible()
    w.manual_compute_check.setChecked(True)
    assert w.easy_note_label.isVisible()
    assert "baselines" in w.easy_note_label.text()
    w.set_advanced(True)                  # visible there: no note needed
    assert not w.easy_note_label.isVisibleTo(w)


# ---------------------------------------------------------------------------
# Wheel
# ---------------------------------------------------------------------------
def test_the_wheel_never_edits_a_combo(qtbot, dta_cycles_path):
    w = _workspace(qtbot, dta_cycles_path)
    w.set_advanced(True)
    combo = w.y_combo
    assert combo.count() > 1
    combo.setFocus()
    index = combo.currentIndex()
    for delta in (-120, 120, -120):
        ev = QWheelEvent(QPointF(5, 5), QPointF(combo.mapToGlobal(QPoint(5, 5))),
                         QPoint(0, 0), QPoint(0, delta), Qt.NoButton, Qt.NoModifier,
                         Qt.NoScrollPhase, False)
        from PySide6.QtWidgets import QApplication
        QApplication.sendEvent(combo, ev)
    assert combo.currentIndex() == index


# ---------------------------------------------------------------------------
# Window on the plot, headline
# ---------------------------------------------------------------------------
def test_select_on_plot_gives_the_typed_window_result(qtbot, dta_example_path):
    w = _workspace(qtbot, dta_example_path)
    w.xmin_edit.setText("350")
    w.xmax_edit.setText("700")
    w._compute()
    typed = w.result_label.text()

    w2 = _workspace(qtbot, dta_example_path)
    w2.pick_window_btn.setChecked(True)
    assert w2._span_selector is not None
    w2._on_window_span(350.0, 700.0)          # what the drag hands over
    assert not w2.pick_window_btn.isChecked() and w2._span_selector is None
    assert (w2.xmin_edit.text(), w2.xmax_edit.text()) == ("350.0", "700.0")
    picked = w2.result_label.text()
    for label in ("Double", "Parallel", r"\|dY\| max"):
        a, b = _number(typed, label), _number(picked, label)
        assert np.isfinite(a) and a == b, label


def test_picking_is_refused_without_a_computable_scan(qtbot):
    w = _workspace(qtbot)
    w.pick_window_btn.setChecked(True)
    assert not w.pick_window_btn.isChecked()
    assert w._span_selector is None


def test_the_headline_repeats_the_selected_method(qtbot, dta_example_path):
    w = _workspace(qtbot, dta_example_path)
    assert w.result_headline.text() == "Tg: —"
    w._compute()
    details = w.result_label.text()
    for button, label in ((w.method_parallel, "Parallel"), (w.method_double, "Double"),
                          (w.method_deriv, r"\|dY\| max")):
        button.setChecked(True)
        head = w.result_headline.text()
        value = float(re.search(r"Tg = ([-\d.]+)", head).group(1))
        assert value == pytest.approx(_number(details, label), abs=0.051)
    w._clear_results()
    assert w.result_headline.text() == "Tg: —"


def test_the_window_unit_follows_the_axis(qtbot, dta_example_path, dta_cycles_path):
    w = _workspace(qtbot, dta_example_path)
    assert w.window_unit_label.text() == "°C"
    w.temp_k_btn.setChecked(True)
    w._refresh_plot()
    assert w.window_unit_label.text() == "K"
    c = _workspace(qtbot, dta_cycles_path)    # opens on the whole run, vs time
    assert c.window_unit_label.text() == "min"


# ---------------------------------------------------------------------------
# Program checks: one line, details on demand
# ---------------------------------------------------------------------------
def test_program_findings_collapse_to_one_counted_line(qtbot, dta_cycles_path):
    w = _workspace(qtbot, dta_cycles_path)
    w.tabs.setCurrentIndex(1)
    n = len(w.program_warning_lines())
    assert n >= 1
    assert w.program_checks_btn.isVisible()
    assert f"{n} points to check" in w.program_checks_btn.text()
    assert not w.program_warning_label.isVisible()
    assert w.program_warning_label.text().count("⚠") == n      # all of it kept
    w.program_checks_btn.click()
    assert w.program_warning_label.isVisible()
    assert "(hide)" in w.program_checks_btn.text()


# ---------------------------------------------------------------------------
# Layout and readability
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("advanced", [False, True])
@pytest.mark.parametrize("size", [(1100, 700), (1440, 900)])
def test_no_control_is_clipped(qtbot, dta_cycles_path, advanced, size):
    w = _workspace(qtbot, dta_cycles_path, size=size)
    w.set_advanced(advanced)
    problems = []
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        qtbot.wait(10)
        for ctl in _controls(w):
            if not ctl.isVisible() or ctl.width() <= 0:
                continue
            need = ctl.minimumSizeHint().width()
            if ctl.width() + 2 < need:
                problems.append(f"tab {w.tabs.tabText(i)}: {type(ctl).__name__} "
                                f"{getattr(ctl, 'text', lambda: '')()!r} {ctl.width()} < {need}")
            area = ctl.parent()
            while area is not None and not isinstance(area, QScrollArea):
                area = area.parent()
            if area is not None:
                vp = area.viewport()
                left = ctl.mapTo(vp, QPoint(0, 0)).x()
                if left < -1 or left + ctl.width() > vp.width() + 2:
                    problems.append(f"tab {w.tabs.tabText(i)}: {ctl.objectName() or type(ctl).__name__} "
                                    f"{getattr(ctl, 'text', lambda: '')()!r} outside the scroll viewport")
    assert not problems, "\n".join(problems)


def test_the_layout_check_does_fail_when_squeezed(qtbot, dta_cycles_path):
    """A clipping test that cannot fail proves nothing: squeeze one button."""
    w = _workspace(qtbot, dta_cycles_path)
    btn = w.compute_btn
    btn.setFixedWidth(20)
    qtbot.wait(10)
    assert btn.width() + 2 < btn.minimumSizeHint().width()


def test_almost_every_control_explains_itself(qtbot, dta_cycles_path):
    w = _workspace(qtbot, dta_cycles_path)
    w.set_advanced(True)
    seen, tipped = 0, 0
    missing = []
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        qtbot.wait(10)
        for ctl in _controls(w):
            if not ctl.isVisible() or ctl.parent() is None:
                continue
            if type(ctl).__name__ in ("QToolButton",):      # matplotlib toolbar
                continue
            seen += 1
            if ctl.toolTip():
                tipped += 1
            else:
                missing.append(getattr(ctl, "text", lambda: "")() or ctl.objectName()
                               or type(ctl).__name__)
    assert seen > 30
    assert tipped / seen >= 0.95, sorted(set(missing))


# ---------------------------------------------------------------------------
# Copy, empty state, drop
# ---------------------------------------------------------------------------
def test_tables_copy_as_tsv(qtbot, dta_cycles_path):
    w = _workspace(qtbot, dta_cycles_path)
    text = w.table_tsv(w.method_table)
    lines = text.split("\n")
    assert len(lines) == 1 + w.method_table.rowCount()
    assert lines[0].split("\t")[0] == w.method_table.horizontalHeaderItem(0).text()
    assert "Ramp 20.00" in text


def test_a_bare_page_says_what_to_do(qtbot):
    w = _workspace(qtbot)
    texts = " ".join(t.get_text() for t in w.plot.ax.texts)
    assert "No thermal data yet" in texts and "drop" in texts
    assert "Open" in w.status_label.text()


def test_a_dropped_file_is_opened(qtbot, dta_example_path):
    w = _workspace(qtbot)
    md = QMimeData()
    md.setUrls([QUrl.fromLocalFile(str(Path(dta_example_path)))])
    ev = QDropEvent(QPointF(10, 10), Qt.CopyAction, md, Qt.LeftButton, Qt.NoModifier)
    w.dropEvent(ev)
    assert w.df is not None
    assert Path(dta_example_path).name in w.file_label.text()


def test_labels_never_force_the_window_wider(qtbot, dta_cycles_path):
    """A non-wrapping label's minimum width can push a window wider than the
    screen; every long label of the page wraps or ignores its width."""
    w = _workspace(qtbot, dta_cycles_path)
    assert w.minimumSizeHint().width() <= 1100
    for lab in w.findChildren(QLabel):
        if len(lab.text()) > 120:
            assert lab.wordWrap(), lab.text()[:60]


# ---------------------------------------------------------------------------
# The panel follows its content; notes get the height of their text
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("advanced", [False, True])
def test_the_panel_is_as_wide_as_its_widest_tab_needs(qtbot, dta_cycles_path, advanced):
    """The panel was pinned to 440 px: right for Segoe UI, too narrow for the
    wider fonts of macOS and Linux (the font of this test run is wider still).
    Its minimum now comes from the content, so nothing can be cut off."""
    w = _workspace(qtbot, dta_cycles_path, size=(1440, 900))
    w.set_advanced(advanced)
    qtbot.wait(20)
    widest = w.tabs.tabBar().sizeHint().width()
    for i in range(w.tabs.count()):
        for area in w.tabs.widget(i).findChildren(QScrollArea):
            widest = max(widest, area.widget().minimumSizeHint().width())
    assert w._left_panel.minimumWidth() >= widest
    assert w._left_panel.width() >= widest
    # every tab of the bar is reachable without a scroll arrow
    assert w.tabs.tabBar().width() >= w.tabs.tabBar().sizeHint().width()


def test_wrapped_notes_get_the_height_of_their_text(qtbot, dta_cycles_path):
    """A wrapping label whose size policy was rebuilt loses height-for-width
    and keeps the height of its narrowest layout: the step hint stood 108 px
    tall around 60 px of text."""
    w = _workspace(qtbot, dta_cycles_path, size=(1440, 900))
    checked = 0
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        qtbot.wait(20)
        for lab in w.tabs.widget(i).findChildren(QLabel):
            if lab.objectName() != "StepHint" or not lab.isVisible():
                continue
            assert lab.sizePolicy().hasHeightForWidth()
            assert abs(lab.height() - lab.heightForWidth(lab.width())) <= 2, lab.text()[:40]
            checked += 1
    assert checked >= 3


def test_the_check_note_keeps_its_padding(qtbot, dta_cycles_path):
    """The note changes name with its state; its padding is only re-read on a
    StyleChange event, and without it the text sat under the coloured border."""
    from core.qt_theme import apply_theme
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    before = app.styleSheet()
    apply_theme(app, dark=True)
    try:
        w = _workspace(qtbot, dta_cycles_path)
        w.tabs.setCurrentIndex(1)
        w.program_checks_btn.click()
        qtbot.wait(20)
        note = w.program_warning_label
        assert note.objectName() == "CheckNote" and note.isVisible()
        assert note.contentsRect().left() >= 9         # 3 px border + padding
    finally:
        app.setStyleSheet(before)


def test_a_long_entry_neither_widens_the_panel_nor_is_cut_in_the_list(qtbot, dta_example_path):
    w = _workspace(qtbot, dta_example_path)
    combo = w.y_combo
    closed = combo.minimumSizeHint().width()
    panel = w._left_panel.minimumWidth()
    long_name = "Heat flow, normalised to the sample mass and corrected for the baseline (W/g)"
    combo.addItem(long_name)
    w._fit_left_panel()
    assert combo.minimumSizeHint().width() == closed
    assert w._left_panel.minimumWidth() == panel
    combo.showPopup()
    try:
        view = combo.view()
        needed = view.fontMetrics().horizontalAdvance(long_name)
        assert needed > combo.width()          # the entry is wider than the closed box
        # ... and readable in full in the open list (a list cannot be wider
        # than the screen: the test display is 800 px with a very wide font)
        screen_width = combo.screen().availableGeometry().width()
        assert view.width() >= min(needed, screen_width - 4)
    finally:
        combo.hidePopup()


# ---------------------------------------------------------------------------
# Whole-run picture, status line
# ---------------------------------------------------------------------------
def test_the_whole_run_caption_does_not_cover_the_segment_numbers(qtbot, dta_cycles_path):
    """Drawn geometry: the caption box and every "#n" label, in pixels."""
    w = _workspace(qtbot, dta_cycles_path, size=(1440, 900))
    w.plot.canvas.draw()
    renderer = w.plot.canvas.get_renderer()
    ax = w.plot.ax
    numbers = [t for t in ax.texts if re.fullmatch(r"#\d+", t.get_text())]
    captions = [t for t in ax.texts if t.get_text().startswith("whole run")]
    assert len(numbers) == 12 and len(captions) == 1
    box = captions[0].get_bbox_patch().get_window_extent(renderer)
    for t in numbers:
        assert not box.overlaps(t.get_window_extent(renderer)), t.get_text()


def test_the_status_line_says_what_was_done(qtbot, dta_example_path):
    w = _workspace(qtbot, dta_example_path)
    status = w.status_label.text()
    assert Path(dta_example_path).name in status
    assert f"{len(w.df)} points" in status and len(w.df) == 2221     # the file's own row count
    w._compute()
    assert "Tg computed" in w.status_label.text()


# ---------------------------------------------------------------------------
# Kinetics checks: one line, details on demand
# ---------------------------------------------------------------------------
def test_kinetics_checks_collapse_to_one_counted_line(qtbot, dta_cycles_path):
    w = _workspace(qtbot, dta_cycles_path)
    w.tabs.setCurrentIndex(3)
    qtbot.wait(20)
    # nothing to check yet: the quiet line is shown as it is, with no toggle
    assert not w.rate_checks_btn.isVisible()
    assert w.rate_warn_banner.isVisible()
    w._on_rate_add_segments()
    w._on_rate_compute()
    qtbot.wait(20)
    n_notes = sum(1 for x in w.rate_warnings if x.severity == "info")
    n_checks = len(w.rate_warnings) - n_notes
    assert n_checks >= 1
    assert w.rate_checks_btn.isVisible()
    assert f"{n_checks} point" in w.rate_checks_btn.text()
    if n_notes:
        assert f"{n_notes} note" in w.rate_checks_btn.text()
    n_critical = sum(1 for x in w.rate_warnings if x.severity == "critical")
    assert n_critical >= 1          # this series is four cycles of one specimen
    assert f"({n_critical} critical)" in w.rate_checks_btn.text()   # the line names them
    assert not w.rate_warn_banner.isVisible()
    assert w.rate_warn_banner.text().count("\n") + 1 == len(w.rate_warnings)   # all of it kept
    # the steps of the tab are in view, not pushed under the list
    assert w.rate_add_seg_btn.visibleRegion().boundingRect().height() > 0
    w.rate_checks_btn.click()
    assert w.rate_warn_banner.isVisible()
    assert "(hide)" in w.rate_checks_btn.text()


# ---------------------------------------------------------------------------
# Nothing said that is not so; nothing acting unseen
# ---------------------------------------------------------------------------
def _first_heating_ramp(w):
    """Index of the first single heating ramp ("#1  heat ..."), not of the
    "All heating segments" entry, on which no tangent is defined."""
    return next(i for i in range(w.segment_combo.count())
                if w.segment_combo.itemText(i).startswith("#") and "heat" in w.segment_combo.itemText(i))


class _Result:
    """A stored result reduced to what the headline reads."""
    warnings = ()
    error = ""
    degenerate = False
    unit = "°C"

    def __init__(self, double, parallel, deriv):
        self.tg_values = (double, parallel, deriv)


def test_the_headline_asks_for_a_check_when_the_methods_disagree(qtbot, dta_example_path, monkeypatch):
    """The headline said "ok" over a result text reading "Methods disagree":
    the agreement was computed for the text only."""
    from dta.dta_science import tg_agreement
    w = _workspace(qtbot, dta_example_path)
    apart = _Result(348.9, 354.5, 361.2)        # 12.3 °C between the extremes
    assert tg_agreement({"Double": 348.9, "Parallel": 354.5, "|dY| max": 361.2},
                        threshold=5.0)["agree"] is False
    monkeypatch.setattr(w, "_current_result", lambda: apart)
    w._refresh_headline()
    assert "check below" in w.result_headline.text() and "ok" not in w.result_headline.text()
    close = _Result(354.0, 354.5, 355.0)
    monkeypatch.setattr(w, "_current_result", lambda: close)
    w._refresh_headline()
    assert w.result_headline.text().endswith("✓ ok")


def test_invert_y_is_the_analysed_signal_and_is_announced(qtbot, dta_example_path):
    """Inverting is not "display only": the area changes sign. A temperature
    read on the X axis cannot depend on the sign of Y, so the three Tg stay."""
    w = _workspace(qtbot, dta_example_path)
    w._compute()
    tg = np.array(w._current_result().tg_values)
    w.calc_xmin_edit.setText("100")
    w.calc_xmax_edit.setText("300")
    w._calc_integrate()
    area = _number(w.calc_result_label.text().replace("=", ":"), r"°C ")
    w.set_advanced(True)
    w.invert_y_check.setChecked(True)
    w._compute()
    np.testing.assert_allclose(np.array(w._current_result().tg_values), tg, atol=1e-6)
    w._calc_integrate()
    flipped = _number(w.calc_result_label.text().replace("=", ":"), r"°C ")
    assert np.isfinite(area) and area != 0.0
    assert flipped == pytest.approx(-area, rel=1e-9)
    assert "Display only" not in w.invert_y_check.toolTip()
    w.set_advanced(False)
    assert "inverted" in w.easy_note_label.text() and w.easy_note_label.isVisible()


def test_the_easy_note_follows_a_record_load(qtbot, dta_example_path):
    """Loading a record resets the derivative source with signals blocked;
    the note went on naming the old one."""
    w = _workspace(qtbot, dta_example_path)
    w.set_advanced(True)
    w.dy_combo.setCurrentIndex(1)
    w.set_advanced(False)
    assert "Derivative source" in w.easy_note_label.text()
    w.load_file(dta_example_path)
    assert w.dy_combo.currentText() == "(same)"
    assert "Derivative source" not in w.easy_note_label.text()


# ---------------------------------------------------------------------------
# Window picking: the real selector, both units, and never left armed
# ---------------------------------------------------------------------------
def _drag(w, x0, x1):
    """Press, move and release on the plot between two X values (data units)."""
    from matplotlib.backend_bases import MouseEvent
    canvas, ax = w.plot.canvas, w.plot.ax
    canvas.draw()
    y = 0.5 * sum(ax.get_ylim())
    (px0, py), (px1, _py) = ax.transData.transform([(x0, y), (x1, y)])
    for name, px in (("button_press_event", px0), ("motion_notify_event", px1),
                     ("button_release_event", px1)):
        canvas.callbacks.process(name, MouseEvent(name, canvas, px, py, button=1))


def test_a_drag_on_the_plot_sets_the_window_in_the_unit_of_the_axis(qtbot, dta_example_path):
    """Through matplotlib's own selector, in °C and in K. The physical check:
    the same drag in kelvin gives the same Tg plus 273.15."""
    w = _workspace(qtbot, dta_example_path, size=(1440, 900))
    w.pick_window_btn.click()
    assert w._picking_window
    _drag(w, 320.0, 380.0)
    assert not w._picking_window and not w.pick_window_btn.isChecked()
    assert float(w.xmin_edit.text()) == pytest.approx(320.0, abs=0.06)
    assert float(w.xmax_edit.text()) == pytest.approx(380.0, abs=0.06)
    tg_c = np.array(w._current_result().tg_values)
    assert np.all(np.isfinite(tg_c))

    w.temp_k_btn.setChecked(True)
    w._refresh_plot()
    w.pick_window_btn.click()
    _drag(w, 320.0 + 273.15, 380.0 + 273.15)
    assert float(w.xmin_edit.text()) == pytest.approx(593.15, abs=0.06)
    assert float(w.xmax_edit.text()) == pytest.approx(653.15, abs=0.06)
    res = w._current_result()
    assert res.unit == "K"
    np.testing.assert_allclose(np.array(res.tg_values), tg_c + 273.15, atol=0.05)


def test_window_picking_is_disarmed_when_the_view_changes(qtbot, dta_cycles_path):
    """Left armed across a scan change, a drag on the whole-run picture wrote
    minutes into the Tg window, later read as °C."""
    w = _workspace(qtbot, dta_cycles_path)
    heat = _first_heating_ramp(w)
    w.segment_combo.setCurrentIndex(heat)
    qtbot.wait(150)
    assert w.compute_btn.isEnabled()
    before = (w.xmin_edit.text(), w.xmax_edit.text())

    w.pick_window_btn.click()
    assert w._picking_window
    w.segment_combo.setCurrentIndex(0)              # the whole run, against time
    assert not w._picking_window and not w.pick_window_btn.isChecked()
    assert "cancelled" in w.status_label.text()

    # a span that still arrives on a view with no Tg sets nothing
    typed = (w.xmin_edit.text(), w.xmax_edit.text())
    w._on_window_span(100.0, 200.0)
    assert (w.xmin_edit.text(), w.xmax_edit.text()) == typed
    assert "No window was set" in w.status_label.text()

    w.segment_combo.setCurrentIndex(heat)
    qtbot.wait(150)
    assert (w.xmin_edit.text(), w.xmax_edit.text()) == before
    for change in (lambda: w.tabs.setCurrentIndex(2), lambda: w.temp_k_btn.setChecked(True)):
        w.tabs.setCurrentIndex(0)
        w.pick_window_btn.click()
        assert w._picking_window
        change()
        assert not w._picking_window


# ---------------------------------------------------------------------------
# A file that cannot be read changes nothing; copies carry everything
# ---------------------------------------------------------------------------
def test_a_file_that_cannot_be_read_leaves_the_record_as_it_was(qtbot, dta_example_path, tmp_path,
                                                               monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    w = _workspace(qtbot, dta_example_path)
    path, rows, label = w.path, len(w.df), w.file_label.text()
    bad = tmp_path / "not_thermal.txt"
    bad.write_text("nothing a thermal instrument wrote\n", encoding="utf-8")
    with pytest.raises(Exception):
        w.load_file(bad)
    assert w.path == path and len(w.df) == rows and w.file_label.text() == label

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    md = QMimeData()
    md.setUrls([QUrl.fromLocalFile(str(bad))])
    w.dropEvent(QDropEvent(QPointF(10, 10), Qt.CopyAction, md, Qt.LeftButton, Qt.NoModifier))
    assert len(shown) == 1 and "not_thermal.txt" in shown[0]      # told, in plain words
    assert w.path == path and len(w.df) == rows                   # and nothing replaced


def test_a_file_dropped_on_the_kinetics_tab_becomes_a_row(qtbot, dta_cycles_path, dta_example_path):
    w = _workspace(qtbot, dta_cycles_path)
    w.tabs.setCurrentIndex(3)
    record = w.path
    md = QMimeData()
    md.setUrls([QUrl.fromLocalFile(str(Path(dta_example_path)))])
    w.dropEvent(QDropEvent(QPointF(10, 10), Qt.CopyAction, md, Qt.LeftButton, Qt.NoModifier))
    assert w.path == record                         # the record on screen is not replaced
    assert w.rate_table.rowCount() == 1


def test_a_copied_table_says_which_rows_are_ticked(qtbot, dta_cycles_path):
    from dta.qt_dta import RATE_COL_USE
    w = _workspace(qtbot, dta_cycles_path)
    w.tabs.setCurrentIndex(3)
    w._on_rate_add_segments()
    assert w.rate_table.rowCount() == 4
    w.rate_table.item(1, RATE_COL_USE).setCheckState(Qt.Unchecked)
    qtbot.wait(20)
    rows = [line.split("\t") for line in w.table_tsv(w.rate_table).split("\n")]
    assert [r[RATE_COL_USE] for r in rows[1:]] == ["yes", "no", "yes", "yes"]
    assert len({len(r) for r in rows}) == 1         # no cell broke the columns


def test_live_buttons_keep_their_explanation(qtbot, dta_cycles_path):
    """The guardrail wrote the reason a button is off into its tooltip, and
    an empty string when it was on: the explanation of a live button was gone."""
    w = _workspace(qtbot, dta_cycles_path)
    assert "single segment" in w.compute_btn.toolTip()          # the whole run: off, and why
    heat = _first_heating_ramp(w)
    w.segment_combo.setCurrentIndex(heat)
    qtbot.wait(150)
    for btn in (w.compute_btn, w.integrate_btn, w.calc_max_btn, w.calc_min_btn, w.export_csv_btn):
        assert btn.isEnabled() and len(btn.toolTip()) > 20, btn.text()
        assert "single segment" not in btn.toolTip()


def test_the_empty_page_says_tg_once(qtbot):
    w = DtaWorkspace()
    qtbot.addWidget(w)
    w.resize(1280, 800)
    w.show()
    qtbot.wait(20)
    assert w.result_headline.isVisible() and w.result_headline.text() == "Tg: —"
    assert not w.result_label.isVisible()       # the same two words, under it


def test_the_status_follows_the_last_calculation(qtbot, dta_example_path):
    """It went on saying "Tg computed" after an integration or a peak search."""
    w = _workspace(qtbot, dta_example_path)
    w._compute()
    assert "Tg computed" in w.status_label.text()
    w.calc_xmin_edit.setText("100")
    w.calc_xmax_edit.setText("300")
    w._calc_integrate()
    assert w.status_label.text().startswith("Area computed from 100 to 300")
    w._calc_find_max()
    assert w.status_label.text().startswith("Maximum found at ")
    w._calc_find_min()
    assert w.status_label.text().startswith("Minimum found at ")


def test_the_status_does_not_claim_a_tg_that_was_not_measured(qtbot, dta_example_path):
    w = _workspace(qtbot, dta_example_path)
    w.set_window(5000.0, 6000.0)                    # no data there
    w._compute()
    assert not any(np.isfinite(v) for v in w._current_result().tg_values)
    assert "could not be measured" in w.status_label.text()
    assert "Tg computed" not in w.status_label.text()
    assert "ok" not in w.result_headline.text()


# ---------------------------------------------------------------------------
# The plot: the view is the curve; a drag zooms on a region; the second axis follows
# ---------------------------------------------------------------------------
def _double_click(w, x):
    from matplotlib.backend_bases import MouseEvent
    canvas, ax = w.plot.canvas, w.plot.ax
    canvas.draw()
    px, py = ax.transData.transform((x, 0.5 * sum(ax.get_ylim())))
    canvas.callbacks.process("button_press_event",
                             MouseEvent("button_press_event", canvas, px, py, button=1, dblclick=True))


def _shows_all_of(limits, values):
    lo, hi = limits
    return lo <= np.nanmin(values) and hi >= np.nanmax(values)


def _fill(limits, values):
    """Fraction of an axis taken by the values (1 = edge to edge)."""
    lo, hi = limits
    return (np.nanmax(values) - np.nanmin(values)) / (hi - lo)


def test_the_view_is_the_curve_not_the_window_or_the_baselines(qtbot, dta_example_path):
    """DTA_example ends at 389 degrees C and the default window is 350-700: the
    axes ran to 700 and down to -20 mW, the curve taking half of the plot. The
    reference is the curve itself, as read from the file."""
    w = _workspace(qtbot, dta_example_path, size=(1440, 900))
    w._compute()
    x, y = w._x, w._y
    assert float(w.xmax_edit.text()) > x.max() + 100        # the window does run past the curve
    ax = w.plot.ax
    assert _shows_all_of(ax.get_xlim(), x) and _shows_all_of(ax.get_ylim(), y)   # nothing cut
    assert _fill(ax.get_xlim(), x) > 0.9 and _fill(ax.get_ylim(), y) > 0.8       # nothing wasted
    assert "Drag across the plot" in w.plot.coords_label.text()                   # and how to zoom


def test_a_drag_across_the_plot_zooms_on_that_region(qtbot, dta_example_path):
    w = _workspace(qtbot, dta_example_path, size=(1440, 900))
    x, y = w._x, w._y
    window = (w.xmin_edit.text(), w.xmax_edit.text())
    ax = w.plot.ax
    _drag(w, 100.0, 200.0)
    assert ax.get_xlim() == pytest.approx((100.0, 200.0), abs=0.5)
    inside = (x >= 100.0) & (x <= 200.0)
    assert _shows_all_of(ax.get_ylim(), y[inside])
    assert _fill(ax.get_ylim(), y[inside]) > 0.8            # Y fitted to the region, not left as it was
    assert _fill(ax.get_ylim(), y) > 1.5                    # (the whole curve would not fit)
    assert "Double-click" in w.status_label.text()
    assert (w.xmin_edit.text(), w.xmax_edit.text()) == window       # a zoom is not a Tg window

    w._refresh_plot()                                       # a redraw keeps the region
    assert ax.get_xlim() == pytest.approx((100.0, 200.0), abs=0.5)
    w._compute()                                            # and so does a computation
    assert ax.get_xlim() == pytest.approx((100.0, 200.0), abs=0.5)

    _double_click(w, 150.0)                                 # everything again
    assert _shows_all_of(ax.get_xlim(), x) and _shows_all_of(ax.get_ylim(), y)
    assert _fill(ax.get_xlim(), x) > 0.9


def test_a_click_is_not_a_zoom(qtbot, dta_example_path):
    w = _workspace(qtbot, dta_example_path, size=(1440, 900))
    view = w.plot.ax.get_xlim()
    _drag(w, 200.0, 200.6)              # about two pixels on this axis
    assert w.plot.ax.get_xlim() == view
    _drag(w, 200.0, 260.0)
    assert w.plot.ax.get_xlim() == pytest.approx((200.0, 260.0), abs=0.5)
    _drag(w, 230.0, 230.0)              # a plain click after a zoom changes nothing either
    assert w.plot.ax.get_xlim() == pytest.approx((200.0, 260.0), abs=0.5)


def _derivative_line(w):
    (line,) = w.ax2.get_lines()
    return np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)


def _derivative_axis_is_fitted(w, lo, hi):
    dx, dy = _derivative_line(w)
    shown = dy[(dx >= lo) & (dx <= hi) & np.isfinite(dy)]
    assert shown.size > 10
    assert _shows_all_of(w.ax2.get_ylim(), shown), (w.ax2.get_ylim(), shown.min(), shown.max())
    assert _fill(w.ax2.get_ylim(), shown) > 0.8, (w.ax2.get_ylim(), shown.min(), shown.max())


def test_the_derivative_axis_follows_the_region_shown(qtbot, dta_example_path):
    """Whoever changes the X range: a drag, the toolbar, a redraw. The
    reference is the derivative curve drawn, cut to the range on screen."""
    w = _workspace(qtbot, dta_example_path, size=(1440, 900))
    w.set_advanced(True)
    w.set_window(60.0, 380.0)
    w.show_deriv_check.setChecked(True)
    qtbot.wait(200)
    assert w.ax2 is not None
    _derivative_axis_is_fitted(w, *w.plot.ax.get_xlim())
    dx, dy = _derivative_line(w)
    whole = dy[np.isfinite(dy)]
    part = dy[(dx >= 100.0) & (dx <= 140.0) & np.isfinite(dy)]
    assert (part.max() - part.min()) < 0.5 * (whole.max() - whole.min())    # so a rescale is visible

    _drag(w, 100.0, 140.0)                                  # a drag
    assert w.plot.ax.get_xlim() == pytest.approx((100.0, 140.0), abs=0.5)
    _derivative_axis_is_fitted(w, 100.0, 140.0)

    w.plot.ax.set_xlim(250.0, 330.0)                        # what the toolbar's pan, Back and Home do
    _derivative_axis_is_fitted(w, 250.0, 330.0)

    w._refresh_plot()                                       # a redraw: a new second axis, same region
    assert w.plot.ax.get_xlim() == pytest.approx((250.0, 330.0), abs=0.5)
    _derivative_axis_is_fitted(w, 250.0, 330.0)


def test_a_box_drawn_with_the_toolbar_does_not_send_the_derivative_off_the_plot(qtbot, dta_example_path):
    """matplotlib applies a zoom box to every axes under it: the second axis
    got the Y range of the box, read on its own scale."""
    from matplotlib.backend_bases import MouseEvent
    w = _workspace(qtbot, dta_example_path, size=(1440, 900))
    w.set_advanced(True)
    w.set_window(60.0, 380.0)
    w.show_deriv_check.setChecked(True)
    qtbot.wait(200)
    canvas, ax = w.plot.canvas, w.plot.ax
    canvas.draw()
    y_lo, y_hi = ax.get_ylim()
    (px0, py0), (px1, py1) = ax.transData.transform([(200.0, y_lo + 0.55 * (y_hi - y_lo)),
                                                     (300.0, y_lo + 0.95 * (y_hi - y_lo))])
    w.plot.toolbar.zoom()                                   # the magnifier of the toolbar
    try:
        for name, px, py in (("button_press_event", px0, py0), ("motion_notify_event", px1, py1),
                             ("button_release_event", px1, py1)):
            canvas.callbacks.process(name, MouseEvent(name, canvas, px, py, button=1))
    finally:
        w.plot.toolbar.zoom()
    # the toolbar rounds the corners of its box to whole pixels (0.4 degrees C here)
    assert ax.get_xlim() == pytest.approx((200.0, 300.0), abs=1.0)     # the box was applied to the signal
    lo, hi = ax.get_ylim()
    assert (hi - lo) < 0.5 * (y_hi - y_lo)                              # in Y too: this is the box, not a refit
    _derivative_axis_is_fitted(w, *ax.get_xlim())                       # and the derivative is whole


def test_select_on_plot_sets_the_window_and_leaves_the_view(qtbot, dta_example_path):
    w = _workspace(qtbot, dta_example_path, size=(1440, 900))
    view = w.plot.ax.get_xlim()
    assert w._zoom_selector is not None and w._span_selector is None
    w.pick_window_btn.click()
    assert w._zoom_selector is None and w._span_selector is not None    # one drag, one meaning
    _drag(w, 320.0, 380.0)
    assert float(w.xmin_edit.text()) == pytest.approx(320.0, abs=0.06)
    assert w.plot.ax.get_xlim() == pytest.approx(view)                  # picking a window is not a zoom
    assert w._zoom_selector is not None and w._span_selector is None


def test_the_view_starts_again_with_another_unit_or_scan(qtbot, dta_cycles_path):
    """A region kept in degrees C is off the plot in kelvin; on another scan it
    is another part of the run."""
    w = _workspace(qtbot, dta_cycles_path, size=(1440, 900))
    ramps = [i for i in range(w.segment_combo.count())
             if w.segment_combo.itemText(i).startswith("#") and "heat" in w.segment_combo.itemText(i)]
    w.segment_combo.setCurrentIndex(ramps[0])
    qtbot.wait(200)
    ax = w.plot.ax
    _drag(w, 600.0, 800.0)
    assert ax.get_xlim() == pytest.approx((600.0, 800.0), abs=1.0)
    w.temp_k_btn.setChecked(True)
    qtbot.wait(200)
    assert _shows_all_of(ax.get_xlim(), w._x) and _fill(ax.get_xlim(), w._x) > 0.9
    w.plot.toolbar.home()               # the toolbar's Home must not go back to the view in degrees C
    assert _shows_all_of(ax.get_xlim(), w._x) and _fill(ax.get_xlim(), w._x) > 0.9
    _drag(w, 900.0, 1100.0)
    assert ax.get_xlim() == pytest.approx((900.0, 1100.0), abs=1.0)
    w.segment_combo.setCurrentIndex(ramps[1])
    qtbot.wait(200)
    assert _shows_all_of(ax.get_xlim(), w._x) and _fill(ax.get_xlim(), w._x) > 0.9


def test_the_whole_run_can_be_zoomed_and_its_signal_follows(qtbot, dta_cycles_path):
    w = _workspace(qtbot, dta_cycles_path, size=(1440, 900))
    assert w.segment_combo.currentIndex() == 0 and w.ax2 is not None    # temperature against time
    (temp,) = [ln for ln in w.plot.ax.get_lines() if ln.get_gid()]
    t, temperature = np.asarray(temp.get_xdata()), np.asarray(temp.get_ydata())
    assert _shows_all_of(w.plot.ax.get_xlim(), t) and _fill(w.plot.ax.get_xlim(), t) > 0.9
    _drag(w, 100.0, 300.0)
    assert w.plot.ax.get_xlim() == pytest.approx((100.0, 300.0), abs=1.0)
    inside = (t >= 100.0) & (t <= 300.0)
    assert _shows_all_of(w.plot.ax.get_ylim(), temperature[inside])
    _derivative_axis_is_fitted(w, 100.0, 300.0)             # here the second axis is the signal
    # a segment that is no longer in view must not leave its "#n" beside the axes
    w.plot.canvas.draw()
    box = w.plot.ax.get_window_extent()
    labels = [t for t in w.plot.ax.texts if t.get_text().startswith("#")]
    assert len(labels) == 12
    outside = [t for t in labels
               if not (box.x0 <= w.plot.ax.transData.transform((t.get_position()[0], 0.0))[0] <= box.x1)]
    assert len(outside) >= 6 and all(t.get_clip_on() for t in outside)


def test_zoom_on_the_tg_window(qtbot, dta_example_path):
    w = _workspace(qtbot, dta_example_path, size=(1440, 900))
    w.set_window(300.0, 380.0)
    w.zoom_to_window()
    lo, hi = w.plot.ax.get_xlim()
    assert lo < 300.0 and hi > 380.0 and (380.0 - 300.0) / (hi - lo) > 0.7
    w.set_window(5000.0, 6000.0)        # no curve there: said, and the view stays
    w.zoom_to_window()
    assert w.plot.ax.get_xlim() == pytest.approx((lo, hi))
    assert "not on this curve" in w.status_label.text()


def _curve_points_under_the_box(w):
    """Points of the curve inside the drawn Tg box, counted in pixels."""
    w.plot.canvas.draw()
    box = w._info_box.get_window_extent(w.plot.canvas.get_renderer())
    pts = w.plot.ax.transData.transform(np.column_stack([w._x, w._y]))
    return int(np.count_nonzero((pts[:, 0] >= box.x0) & (pts[:, 0] <= box.x1)
                                & (pts[:, 1] >= box.y0) & (pts[:, 1] <= box.y1)))


def test_the_tg_box_keeps_off_the_curve(qtbot, dta_example_path):
    """With the view fitted to the curve there is no spare band at the top:
    the box goes to the top corner the curve leaves free. Checked on the
    drawing: no point of the curve inside the box."""
    w = _workspace(qtbot, dta_example_path, size=(1440, 900))
    w._compute()
    assert w._info_box.get_ha() == "left" and _curve_points_under_the_box(w) == 0
    _drag(w, 285.0, 385.0)              # the maximum of the curve (near 295) is now on the left
    assert w._info_box.get_ha() == "right" and _curve_points_under_the_box(w) == 0
    _double_click(w, 300.0)
    assert w._info_box.get_ha() == "left" and _curve_points_under_the_box(w) == 0

