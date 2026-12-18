"""
qt_theme.py — ONE centralized stylesheet and palette, replacing main.py's
_apply_futuristic_style and ui_dta_processing.py's _apply_modern_style — two
inconsistent, ad hoc ttk style functions, one of which globally mutates
ttk.Style() with no teardown (re-theming the whole app whenever the DTA tool
opened). Every Qt window should apply this once and never define its own.

Palette: a deep teal accent (distinct from matplotlib's default color cycle,
so it never fights with plotted data) on a cool, quiet sage-grey ground —
built to read as a coherent instrument-control tool, not a default-themed
utility window.
"""
from __future__ import annotations

import sys

PALETTE = {
    "bg": "#eef1ee",
    "bg_alt": "#e5e9e4",
    "card": "#f7f9f6",
    "ink": "#202b26",
    "muted": "#5b6b62",
    "border": "#d3dbd2",
    "accent": "#3c6e71",
    "accent_hover": "#2f5658",
    "accent_ink": "#ffffff",
    "selection_bg": "#dcebea",
    "warn": "#a8662b",
    "critical": "#a8402f",
    "critical_bg": "#f6e4df",
}

# Dark variant (deferred M7 item). Applies to the Qt chrome only —
# matplotlib plot areas deliberately stay white so on-screen plots always
# match what PNG/SVG/PDF export produces (publication figures are white).
DARK_PALETTE = {
    "bg": "#1d2320",
    "bg_alt": "#171c19",
    "card": "#252c28",
    "ink": "#dbe4de",
    "muted": "#93a29a",
    "border": "#39423d",
    "accent": "#4d8f93",
    "accent_hover": "#67a9ad",
    "accent_ink": "#0e1412",
    "selection_bg": "#2f4341",
    "warn": "#c98844",
    "critical": "#c05a47",
    "critical_bg": "#3a2723",
}

# The FIRST family must exist on the platform: a missing first choice makes
# Qt search every installed font for an alias (a visible start-up delay on
# macOS, "Populating font family aliases took ... ms").
if sys.platform == "darwin":
    _FONT_FAMILY = '"Helvetica Neue", Arial, sans-serif'
    _MONO_FAMILY = 'Menlo, Monaco, monospace'
elif sys.platform.startswith("win"):
    _FONT_FAMILY = '"Segoe UI", Arial, sans-serif'
    _MONO_FAMILY = 'Consolas, "Cascadia Mono", monospace'
else:
    _FONT_FAMILY = '"DejaVu Sans", "Liberation Sans", sans-serif'
    _MONO_FAMILY = '"DejaVu Sans Mono", "Liberation Mono", monospace'


CHECK_QSS = """
QCheckBox::indicator, QMenu::indicator, QListView::indicator,
QTreeView::indicator, QTableView::indicator {
    width: 13px; height: 13px; border: 1px solid #8a97b5; border-radius: 3px;
    background: transparent;
}
QCheckBox::indicator:checked, QMenu::indicator:checked,
QListView::indicator:checked, QTreeView::indicator:checked,
QTableView::indicator:checked {
    background: #3b82f6; border-color: #3b82f6;
    image: none;
}
/* Radio buttons too: left to the native painter they take the colours of the
   SYSTEM palette, and an unticked one disappears when the system and the
   theme disagree (a dark-mode computer running the light theme). */
QRadioButton::indicator {
    width: 13px; height: 13px; border: 1px solid #8a97b5; border-radius: 7px;
    background: transparent;
}
QRadioButton::indicator:checked {
    border-color: #3b82f6;
    background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
                                stop:0 #3b82f6, stop:0.5 #3b82f6,
                                stop:0.6 transparent, stop:1 transparent);
    image: none;
}
QRadioButton::indicator:disabled {
    border-color: #6b7280;
}
"""


def build_stylesheet(palette: dict = PALETTE) -> str:
    p = palette
    return f"""
    * {{
        font-family: {_FONT_FAMILY};
        color: {p['ink']};
    }}
    QMainWindow, QWidget {{
        background: {p['bg']};
    }}
    QWidget#Sidebar {{
        background: {p['bg_alt']};
        border-right: 1px solid {p['border']};
    }}
    QListWidget#NavList {{
        background: transparent;
        border: none;
        font-size: 13px;
        padding: 8px 4px;
    }}
    QListWidget#NavList::item {{
        padding: 9px 12px;
        border-radius: 4px;
        margin: 2px 4px;
    }}
    QListWidget#NavList::item:selected {{
        background: {p['accent']};
        color: {p['accent_ink']};
    }}
    QListWidget#NavList::item:hover:!selected {{
        background: {p['selection_bg']};
    }}
    QWidget#Card {{
        background: {p['card']};
        border: 1px solid {p['border']};
        border-radius: 4px;
    }}
    QLabel#SectionTitle {{
        font-size: 15px;
        font-weight: 600;
        color: {p['ink']};
    }}
    QLabel#SectionNote {{
        font-size: 12px;
        color: {p['muted']};
    }}
    /* Warning banners. Three objectNames rather than three stylesheets set
       from code: the severity of a banner is a state of the widget, and a
       widget that paints itself cannot be restyled by a theme switch. The
       clean state is deliberately quiet (no fill, muted text) so that a
       series with nothing wrong does not look like an alarm that was
       dismissed -- "no alarms on unknown facts". */
    QLabel#WarningBanner {{
        background: {p['critical_bg']};
        border: 1px solid {p['warn']};
        border-left: 3px solid {p['warn']};
        border-radius: 3px;
        padding: 7px 9px;
        font-size: 12px;
        color: {p['ink']};
    }}
    QLabel#WarningBannerCritical {{
        background: {p['critical_bg']};
        border: 1px solid {p['critical']};
        border-left: 3px solid {p['critical']};
        border-radius: 3px;
        padding: 7px 9px;
        font-size: 12px;
        color: {p['ink']};
    }}
    QLabel#WarningBannerOk {{
        background: transparent;
        border: none;
        border-left: 3px solid {p['border']};
        padding: 7px 9px;
        font-size: 12px;
        color: {p['muted']};
    }}
    QPushButton {{
        background: {p['card']};
        border: 1px solid {p['border']};
        border-radius: 4px;
        padding: 7px 14px;
        font-size: 13px;
    }}
    QPushButton:hover {{
        background: {p['selection_bg']};
    }}
    QPushButton#Primary {{
        background: {p['accent']};
        color: {p['accent_ink']};
        border: 1px solid {p['accent_hover']};
        font-weight: 600;
    }}
    QPushButton#Primary:hover {{
        background: {p['accent_hover']};
    }}
    QPushButton#UnitSwitchLeft, QPushButton#UnitSwitchRight {{
        padding: 5px 16px;
        font-weight: 600;
    }}
    QPushButton#UnitSwitchLeft {{
        border-top-right-radius: 0px;
        border-bottom-right-radius: 0px;
        border-right: none;
    }}
    QPushButton#UnitSwitchRight {{
        border-top-left-radius: 0px;
        border-bottom-left-radius: 0px;
    }}
    QPushButton#UnitSwitchLeft:checked, QPushButton#UnitSwitchRight:checked {{
        background: {p['accent']};
        color: {p['accent_ink']};
        border-color: {p['accent_hover']};
    }}
    QPushButton#UnitSwitchLeft:hover:!checked, QPushButton#UnitSwitchRight:hover:!checked {{
        background: {p['selection_bg']};
    }}
    QPushButton#UnitSwitchLeft:disabled, QPushButton#UnitSwitchRight:disabled {{
        color: {p['muted']};
        background: {p['bg_alt']};
    }}
    QTableView, QTreeView {{
        background: {p['card']};
        alternate-background-color: {p['bg_alt']};
        border: 1px solid {p['border']};
        gridline-color: {p['border']};
        selection-background-color: {p['selection_bg']};
        selection-color: {p['ink']};
        font-size: 13px;
    }}
    QHeaderView::section {{
        background: {p['bg_alt']};
        border: none;
        border-bottom: 1px solid {p['border']};
        padding: 6px 8px;
        font-size: 11px;
        font-weight: 600;
        color: {p['muted']};
        text-transform: uppercase;
    }}
    QStatusBar {{
        background: {p['bg_alt']};
        border-top: 1px solid {p['border']};
        color: {p['muted']};
        font-size: 12px;
    }}
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background: {p['card']};
        border: 1px solid {p['border']};
        border-radius: 3px;
        padding: 4px 6px;
        font-size: 13px;
    }}
    QLineEdit:focus, QComboBox:focus {{
        border: 1px solid {p['accent']};
    }}
    QTabWidget::pane {{
        border: 1px solid {p['border']};
        background: {p['card']};
    }}
    QTabBar::tab {{
        background: {p['bg_alt']};
        border: 1px solid {p['border']};
        border-bottom: none;
        padding: 6px 14px;
        font-size: 12.5px;
    }}
    QTabBar::tab:selected {{
        background: {p['card']};
        font-weight: 600;
    }}
    QSplitter::handle {{
        background: {p['border']};
    }}
    QGroupBox {{
        border: 1px solid {p['border']};
        border-radius: 4px;
        margin-top: 10px;
        padding-top: 6px;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 8px;
        padding: 0 4px;
        color: {p['muted']};
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
    }}
    /* Thermal workspace (2.10): a top bar for file / scan / unit, a result
       card, step hints, and amber notes. Amber = "check this", never red:
       red is kept for what is physically impossible. */
    QFrame#DtaTopBar {{
        background: {p['card']};
        border: 1px solid {p['border']};
        border-radius: 4px;
    }}
    QFrame#DtaTopBar QLabel, QFrame#DtaTopBar QCheckBox {{
        background: transparent;
    }}
    QLabel#TopBarLabel {{
        color: {p['muted']};
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
    }}
    QLabel#StepHint {{
        background: {p['bg_alt']};
        border-left: 3px solid {p['accent']};
        border-radius: 3px;
        padding: 6px 9px;
        font-size: 12px;
        color: {p['ink']};
    }}
    QLabel#ResultHeadline {{
        font-size: 17px;
        font-weight: 600;
        color: {p['ink']};
        padding: 2px 0px;
    }}
    QLabel#ResultDetails {{
        font-size: 12px;
        color: {p['ink']};
    }}
    QPushButton#ChecksToggle {{
        background: transparent;
        border: none;
        border-left: 3px solid {p['warn']};
        border-radius: 0px;
        padding: 6px 9px;
        text-align: left;
        font-size: 12px;
        font-weight: 600;
        color: {p['ink']};
    }}
    QPushButton#ChecksToggle:hover {{
        background: {p['selection_bg']};
    }}
    QLabel#CheckNote {{
        background: transparent;
        border-left: 3px solid {p['warn']};
        padding: 6px 9px;
        font-size: 12px;
        color: {p['ink']};
    }}
    QLabel#GroupLabel {{
        color: {p['muted']};
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        margin-top: 6px;
    }}
    /* Scroll bars. Without these rules a style sheet leaves them to the
       classic Windows painter: a hatched track and arrow boxes, in both
       schemes. A plain track and a rounded handle; no arrow buttons. */
    QScrollBar:vertical {{
        background: {p['bg_alt']};
        width: 12px;
        margin: 0px;
        border: none;
    }}
    QScrollBar:horizontal {{
        background: {p['bg_alt']};
        height: 12px;
        margin: 0px;
        border: none;
    }}
    QScrollBar::handle:vertical {{
        background: {p['muted']};
        min-height: 28px;
        margin: 2px;
        border-radius: 4px;
    }}
    QScrollBar::handle:horizontal {{
        background: {p['muted']};
        min-width: 28px;
        margin: 2px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {{
        background: {p['ink']};
    }}
    QScrollBar::add-line, QScrollBar::sub-line {{
        width: 0px;
        height: 0px;
        border: none;
        background: none;
    }}
    QScrollBar::add-page, QScrollBar::sub-page {{
        background: none;
    }}
    QAbstractScrollArea::corner {{
        background: {p['bg_alt']};
        border: none;
    }}
    """ + CHECK_QSS


_applied_palette = None   # set by apply_theme; None while no theme was applied


def current_palette():
    """The palette apply_theme used last, or None when no theme was applied
    (a bare widget in a test). Widgets that draw something themselves, such as
    the plot toolbar icons, read their colours here."""
    return _applied_palette


def apply_theme(app, palette: dict = PALETTE, *, dark: bool = False) -> None:
    global _applied_palette
    # Before setStyleSheet: widgets re-read the palette on the StyleChange it sends.
    _applied_palette = DARK_PALETTE if dark else palette
    app.setStyleSheet(build_stylesheet(_applied_palette))
