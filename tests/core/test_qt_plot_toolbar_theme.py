"""The plot toolbar icons are drawn in the theme's text colour.

matplotlib colours its toolbar icons from the SYSTEM palette. PRISM's theme is
a style sheet, so the two can disagree: black icons on the dark bar on a
computer in light mode (the default appearance of macOS), white icons on the
light bar on a dark-mode computer running the light theme.

The check is on pixels: every opaque pixel of an icon has the palette's "ink"
colour, read from the palette table itself.
"""
from __future__ import annotations

import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

import core.qt_theme as qt_theme
from core.qt_widgets import PlotWidget


@pytest.fixture
def themed_app(qapp, monkeypatch):
    """Apply themes inside a test and leave the application as it was."""
    before = qapp.styleSheet()
    monkeypatch.setattr(qt_theme, "_applied_palette", None)
    yield qapp
    qapp.setStyleSheet(before)


def _icon_colours(plot, callback="home"):
    """The set of colours of the opaque pixels of one toolbar icon."""
    action = plot.toolbar._actions[callback]
    image = action.icon().pixmap(24, 24).toImage()
    colours = set()
    for y in range(image.height()):
        for x in range(image.width()):
            c = image.pixelColor(x, y)
            if c.alpha() == 255:
                colours.add(c.name())
    return colours


def test_icons_take_the_ink_of_the_theme_and_follow_a_switch(themed_app, qtbot):
    qt_theme.apply_theme(themed_app, dark=True)
    plot = PlotWidget()               # on screen during the switch
    qtbot.addWidget(plot)
    plot.show()
    qtbot.waitExposed(plot)
    other = PlotWidget()              # on a page that is not shown
    qtbot.addWidget(other)
    dark_ink = {QColor(qt_theme.DARK_PALETTE["ink"]).name()}
    for callback in ("home", "back", "forward", "pan", "zoom", "save_figure"):
        assert _icon_colours(plot, callback) == dark_ink
    assert _icon_colours(other) == dark_ink

    qt_theme.apply_theme(themed_app, dark=False)      # View > Dark mode, unticked
    QApplication.processEvents()
    light_ink = {QColor(qt_theme.PALETTE["ink"]).name()}
    assert _icon_colours(plot) == light_ink
    other.show()                      # its page is opened after the switch
    qtbot.waitExposed(other)
    assert _icon_colours(other) == light_ink


def test_the_two_inks_are_readable_on_their_toolbar():
    """The colour used is one that can be seen: WCAG contrast of ink on the
    window background, both schemes (3:1 is the floor for a graphic)."""
    def luminance(hex_colour):
        c = QColor(hex_colour)
        parts = []
        for v in (c.redF(), c.greenF(), c.blueF()):
            parts.append(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
        return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]

    for palette in (qt_theme.PALETTE, qt_theme.DARK_PALETTE):
        hi, lo = sorted((luminance(palette["ink"]), luminance(palette["bg"])), reverse=True)
        assert (hi + 0.05) / (lo + 0.05) >= 3.0


def test_without_a_theme_the_icons_are_left_to_matplotlib(themed_app, qtbot):
    assert qt_theme.current_palette() is None
    plot = PlotWidget()
    qtbot.addWidget(plot)
    assert plot._toolbar_ink is None
