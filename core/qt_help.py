"""
qt_help.py — in-app Help: the F1 quick-start guide (per-workspace, written
for a group member opening the app for the first time) and the About
dialog (versions + the citations the reference databases ask for).

docs/USER_GUIDE.md is generated from this file — run tools/make_user_guide.py
after editing, never edit the markdown directly.
"""
from __future__ import annotations

from typing import Optional

from PySide6.QtWidgets import QDialog, QTextBrowser, QVBoxLayout, QWidget

# Single source of the app version: shown in the window title and About,
# and matched by the git tag at release time.
APP_VERSION = "2.10.0"
APP_NAME = "PRISM"
APP_TAGLINE = "Platform for Research In Spectroscopy & Materials"


def asset_path(name: str) -> str:
    """Path to a bundled asset (repo-root assets/ in dev, or the PyInstaller
    bundle dir when frozen)."""
    import os
    import sys
    if hasattr(sys, "_MEIPASS"):
        base = sys._MEIPASS
    else:
        # this file lives in core/, so assets/ is one level up at repo root
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "assets", name)


# Credits — shown from the Modules toolbar and the Help menu.
# <!-- PRISM was imagined, specified, and battle-tested by Sam Souda. -->
CREDITS_HTML = """
<div style='text-align:center'><h2>PRISM</h2>
<p><i>Platform for Research In Spectroscopy &amp; Materials</i></p></div>
<p>Developed in the NOME group, Washington State University.<br>
Supported by the U.S. Department of Energy.<br>
Thanks to Prof. John S. McCloy for the trust.</p>
<p>Reference databases: RRUFF (Lafuente et al. 2015), AMCSD (Downs &amp;
Hall-Wallace 2003), plus whatever XRD card databases you register yourself
&mdash; full citations in About.</p>
<!-- conceived and directed by Sam Souda -->
<p style='font-size:8pt; color:#888'>made with ChatGPT, improved with Claude&nbsp;&nbsp;&middot;&nbsp;&nbsp;s.s.</p>
"""
HELP_HTML = """
<h1>PRISM quick-start guide</h1>

<p>PRISM imports, processes and analyses spectra and patterns: Raman, XRD,
XAS, thermal analysis (DTA / DSC / TGA), SAXS/WAXS and glass compositions.
Data come in once, through the Library, and every technique workspace works
on them.</p>
<p><i>How to read this guide.</i> Text in <b>bold</b> is a label exactly as
it appears on screen. <b>File &rsaquo; Save project as&hellip;</b> means: open
the <b>File</b> menu, then choose <b>Save project as&hellip;</b>. Each
technique also has a longer guide under <b>Help &rsaquo; Module guides</b>.</p>

<h2>Getting started</h2>

<h3>1. Install PRISM</h3>
<ul>
<li><i>Windows:</i> download <code>PRISM-&lt;version&gt;-windows-x64-setup.exe</code>
from the latest release
(<a href="https://github.com/sams808/PRISM/releases/latest">github.com/sams808/PRISM/releases/latest</a>)
and run it. No administrator rights are needed. Windows SmartScreen may warn
because the installer is not code-signed: click <i>More info</i>, then
<i>Run anyway</i>.</li>
<li><i>macOS 14 or later</i> (Apple silicon and Intel): open Terminal and
run<br>
<code>curl -fsSL https://raw.githubusercontent.com/sams808/PRISM/main/packaging/install_mac.sh | bash</code><br>
The same line updates an existing installation.</li>
<li><i>From source</i> (Python 3.11, any system): see the README on GitHub.
Only this route includes Larch (XAS normalisation and EXAFS) and glasspy
(GlassNet predictions).</li>
</ul>

<h3>2. Switch on your modules</h3>
<p>A fresh install shows only <b>Home</b> and <b>Library</b> in the left
rail: every technique module starts switched off.</p>
<ol>
<li>On the Home page, click <b>Choose modules&hellip;</b> (or use
<b>Settings &rsaquo; Modules&hellip;</b>).</li>
<li>Tick <b>Enabled</b> on the card of each technique used on this computer,
or click a preset: <b>Raman station</b> (Raman, Fitting, Processing and
Figures), <b>All modules</b> or <b>None</b>.</li>
<li>Close the dialog. The workspaces of the enabled modules appear in the
left rail. The choice is remembered for this user.</li>
</ol>

<h3>3. Import data</h3>
<ol>
<li>Click <b>Import files&hellip;</b> (Home page or Library; <code>Ctrl+O</code>),
or drop files anywhere on the window.</li>
<li>PRISM recognises the format and adds one entry per spectrum to the
<b>Library</b>.</li>
<li>If a file is not recognised, or the wrong columns are read, use
<b>Custom import&hellip;</b> (<code>Ctrl+I</code>): choose the <b>Parser</b>,
the <b>X column</b> and the <b>Y column</b>, check the preview, then click
<b>Import</b>.</li>
<li>To import a table copied from Excel, Origin or a text editor, use
<b>File &rsaquo; Paste data from clipboard</b> (<code>Ctrl+Shift+V</code>).</li>
</ol>

<h3>4. Open a workspace</h3>
<p>Click a workspace in the left rail, for example <b>Raman</b> or
<b>XRD ID</b>. The workspace lists the Library spectra. Every derived
spectrum (baseline-subtracted, smoothed, combined, fitted&hellip;) is written
back to the Library as a new entry; the original is never changed.
<b>Undo</b> (<code>Ctrl+Z</code>) steps back through Library changes.
The XAS, HT-XRD and SAXS/WAXS workspaces also have their own import
buttons.</p>

<h3>5. Save the session</h3>
<p><b>File &rsaquo; Save project as&hellip;</b> (<code>Ctrl+S</code>) writes
one <code>.prism</code> file. It holds the Library (with the data arrays
themselves, derived spectra and accepted identifications), the Peak Fitting
parameters, the XAS objects and the HT-XRD series, so the project still
opens when the original files have moved. <b>File &rsaquo; Open
project&hellip;</b> (<code>Ctrl+Shift+O</code>) reopens it. Older project
files still load.</p>

<h2>Home</h2>
<p><i>What it is for.</i> The start page: quick actions, one card per enabled
module, and the reference databases installed on this computer.</p>
<ul>
<li>The buttons at the top are <b>Import files&hellip;</b>,
<b>Open project&hellip;</b>, <b>Quick-start guide</b> and
<b>Settings&hellip;</b>.</li>
<li>Each enabled module has a card with one button per workspace. With no
module enabled, the page shows <b>Choose modules&hellip;</b> instead.</li>
<li><b>Reference databases&hellip;</b> lists what is installed: RRUFF, AMCSD,
registered XRD card databases, CIF folders and your Raman reference
library.</li>
</ul>
<p><i>Moving databases to another computer</i> (for example the
spectrometer's PC). In <b>Settings &rsaquo; Reference databases&hellip;</b>,
<b>Export databases&hellip;</b> packs the installed databases into one
folder. On the other computer, <b>Import a database pack&hellip;</b>
installs that folder where PRISM expects it. Share a pack only with people
who hold the same rights to every database in it.</p>

<h2>Library</h2>
<p><i>What it is for.</i> Bringing data in, checking them, combining them,
and sending derived spectra out as text.</p>
<p><i>Formats recognised automatically:</i></p>
<ul>
<li>plain XY text and CSV tables; JCAMP-DX;</li>
<li>TA SDT thermal exports;</li>
<li>SAXS EDF (ASCII);</li>
<li>Rigaku <code>.rasx</code>;</li>
<li>Thermo OMNIC files (DXR Raman microscope): <code>.spa</code> spectra with
their stage position, S/N and exposure; <code>.mapx</code> maps as one mean
spectrum per region plus, for maps of up to 2000 spectra, one spectrum per
pixel with its stage position in micrometres. OMNIC <code>.txt</code> and
<code>.csv</code> exports load as plain tables.</li>
</ul>
<p><i>Steps.</i></p>
<ol>
<li>Import files (see Getting started). Click a row to preview it.</li>
<li>Right-click rows for <b>Rename&hellip;</b>, <b>Duplicate</b>,
<b>Move up</b> / <b>Move down</b>, <b>Combine / scale&hellip;</b>, export as
text, or delete.</li>
<li><b>Combine / scale selected&hellip;</b>: with several spectra selected,
<b>Sum</b>, <b>Average</b> or <b>Subtract (1st &minus; rest)</b>, with
optional weights; with one spectrum selected, scale it by a <b>Factor</b>
and an <b>Offset</b>. The result is a new spectrum.</li>
<li><b>File &rsaquo; Export selected as text&hellip;</b> (<code>Ctrl+E</code>)
writes two-column text files for Origin, Excel or a notebook.</li>
</ol>
<p><i>Undo.</i> <b>Undo</b> (<code>Ctrl+Z</code>) steps back through Library
changes: deletes, renames, duplicates, combine results, applied baselines and
accepted identifications.</p>

<h2>Raman (workbench)</h2>
<p><i>What it is for.</i> Everything done to a set of Raman spectra:
compare, clean, correct, measure and export. The ribbon on top has eight
tabs: Spectra, Display, Process, Transform, Analyze, Identify, Sequence and
Export.</p>
<p><i>What you need.</i> Spectra in the Library, in any recognised format.
Set the laser wavelength of each spectrum (right-click &rsaquo;
<b>Properties&hellip;</b>) when converting units or searching databases.</p>
<p><i>The spectra list.</i> The tick shows a spectrum on the plot. The
highlight makes it the target of an operation (Ctrl- or Shift-click for
several). Clicking a spectrum always shows it. <b>Show all</b>,
<b>Hide all</b> and <b>Only selected</b> change the ticks; the filter box
above the list hides entries by name (useful for the pixels of a map).</p>
<p><i>A typical session.</i></p>
<ol>
<li><b>Spectra</b> tab: <b>Files&hellip;</b> or <b>Folder&hellip;</b> imports
spectra (the Library import works too).</li>
<li><b>Display</b> tab: choose <b>Overlay</b>, <b>Stacked</b> (spacing set by
<b>Shift</b>) or <b>Panels</b>.</li>
<li><b>Process</b> tab: click an operation, for example
<b>Advanced baseline</b>. A panel opens under the ribbon.</li>
<li>Set the parameters. <b>Pick&hellip;</b> fills a field from clicks on the
plot: one click per value, two per range, as many ranges or points as
needed. Right-click, Esc or <b>Done</b> ends the picking; the picked ranges
and points are shaded on the plot.</li>
<li><b>Preview</b> draws the result dashed. Nothing is changed yet.</li>
<li><b>Apply</b> writes the result to the Library as new spectra (undo:
<code>Ctrl+Z</code>). <b>Treat all shown spectra</b> applies it to every
ticked spectrum; <b>Hide originals</b> unticks the inputs afterwards.</li>
<li><b>Export</b> tab: save the data or the plot.</li>
</ol>
<p><i>What each tab holds.</i></p>
<ul>
<li><b>Spectra</b>: import files, a folder or the clipboard (<b>Paste</b>);
<b>Rename&hellip;</b>, <b>Duplicate</b>, <b>Properties&hellip;</b> (colour,
line style and width, display offset and scale, legend text, laser
wavelength, notes), <b>Remove</b>, <b>Remove all</b>; <b>Sort</b> by name,
laser wavelength, acquisition time or maximum; <b>Colour by property</b>
(maximum, area, centre of gravity, laser &lambda;&hellip;).</li>
<li><b>Display</b>: layout (<b>Overlay</b>, <b>Stacked</b>, <b>Panels</b>,
<b>Difference</b> of two spectra); colour scheme, line width, lines or
points, legend position; display-only <b>Normalize</b> and smoothing;
<b>Log y</b>, <b>Grid</b>, <b>Zero line</b>; <b>Show x as</b> another unit
(nm, cm&#8315;&sup1;, Raman shift, eV; Raman shift needs the laser
&lambda;); <b>Flip x</b>; <b>Peak labels</b> above a threshold;
<b>Found peaks</b>; <b>Cursor</b> readout of every shown spectrum;
<b>Annotate</b> by clicking. <b>Plot settings&hellip;</b> opens a panel for
titles, limits, font size, the unit of the measured x axis
(<b>Data x unit</b>) and the peak-label options (x / y / both, digits,
angle).</li>
<li><b>Process</b>: <b>Simple baseline</b> (mean of a signal-free range),
<b>Linear baseline</b> (through one or two ranges), <b>Advanced baseline</b>
(arPLS, ALS, polynomial, spline, rubberband, or through anchor points
clicked on the plot; it can also output the baseline itself);
<b>Normalize</b> (peak, area, min&ndash;max, value at x, peak in a range);
<b>Smooth</b> (Savitzky-Golay, moving or triangular average, median,
percentile filter); <b>Remove spikes</b>; <b>Remove a peak</b>;
<b>Cut off</b>; <b>Offset / stretch</b>; <b>SNV</b>; <b>Detrend</b>;
<b>MSC against a reference</b>.</li>
<li><b>Transform</b>: <b>Arithmetic with a reference</b>;
<b>Scaled subtraction</b> (A &minus; k&middot;B with a live slider);
<b>Sensitivity correction</b>; <b>Average / median</b>; <b>Merge</b>;
<b>Convert x axis</b> (wavelength, Raman shift, wavenumber, eV; optional cut
below a value); <b>Derivative</b> (orders 1 to 4);
<b>Interpolate / resample</b>; <b>Calibrate x axis</b> against reference
lines.</li>
<li><b>Analyze</b>: <b>Peaks &amp; FWHM</b> (detected automatically, or
pointed at by hand and added to the detected peaks or replacing them); the
<b>Peak table&hellip;</b> window; <b>Integrate</b> (zero or linear baseline,
centre of gravity); <b>Extract data</b> (one row per spectrum);
<b>Statistics</b>; shortcuts to Peak Fitting and to mixture analysis in
Calculations. Tables land in <b>Results</b> under the plot
(<b>Copy</b>, <b>Save CSV&hellip;</b>).</li>
<li><b>Identify</b>: <b>Search in Raman ID</b>;
<b>Add selected to my library&hellip;</b>; a quick similarity ranking against
your own library (<b>Rank my library</b>); CIF structure overlays
(<b>Import CIF&hellip;</b>, <b>CIF manager&hellip;</b>).</li>
<li><b>Sequence</b>: in any operation panel, <b>Add to sequence</b> records
the operation and its parameters as a step. <b>Show steps</b> lists the
steps (double-click one to reopen it). Run the sequence
<b>On highlighted spectra</b>, <b>On all shown</b> or
<b>On a folder&hellip;</b>; <b>Save&hellip;</b> and <b>Load&hellip;</b>
keep it as a JSON file.</li>
<li><b>Export</b>: <b>Text files&hellip;</b>, <b>Combined CSV&hellip;</b>,
<b>JCAMP-DX&hellip;</b>, <b>Copy data</b>; <b>Export plot&hellip;</b> as PNG,
SVG, PDF, EPS or TIFF at a chosen dpi, <b>Copy plot</b>,
<b>Print&hellip;</b>; the results table as CSV.</li>
</ul>
<p><i>Watch out.</i></p>
<ul>
<li>The display options (<b>Normalize</b>, smoothing, <b>Show x as</b>)
change the drawing only. To change the data, use an operation from
Process or Transform.</li>
<li>Broad glass bands need a stiff baseline: in <b>Advanced baseline</b>,
set &lambda; to about 1e7 (see Baseline).</li>
</ul>

<h2>Raman ID (RRUFF)</h2>
<p><i>What it is for.</i> Identifying the minerals in a Raman spectrum,
against the RRUFF database and against your own reference library.</p>
<p><i>What you need.</i> A spectrum in the Library and the RRUFF database on
this computer. The first time, click <b>Download RRUFF database&hellip;</b>:
it downloads from rruff.net and builds the index in the background, no
Python needed, and is safe to re-run if interrupted.
<b>Download AMCSD structures&hellip;</b> is needed only to overlay predicted
XRD patterns.</p>
<ol>
<li>Choose the query spectrum at the top.</li>
<li>Choose <b>Match by</b>: <b>Peak positions</b>, or whole-spectrum
similarity (<b>Spectrum similarity (Pearson)</b> or
<b>Spectrum similarity (Euclidean)</b>).</li>
<li>For peak positions: click <b>Auto-find peaks from spectrum</b>, then edit
the list by hand if needed (add a weak band, delete a spike). Set the
<b>Tolerance (cm&#8315;&sup1;)</b>.</li>
<li>For similarity: choose what to <b>Compare</b> (raw spectra, smoothed,
1st or 2nd derivative; derivatives remove a fluorescence slope), an optional
<b>x range</b>, and the <b>Sources</b>: <b>RRUFF</b>, <b>My library</b> or
both.</li>
<li>Narrow the candidates with the database filters: <b>Laser &lambda;</b>
(matched within &plusmn;2 nm, so 532 also covers 532.6),
<b>Orientation</b>, <b>Scan</b> (high-resolution or broad survey) and
<b>Quality</b>.</li>
<li>Click <b>Find matches</b>. Click a hit to overlay it; Shift- or
Ctrl-click to overlay several.</li>
<li>Judge the overlay. When a phase is convincing, click
<b>Accept selected candidate as identification</b>.</li>
<li>Mixtures: after an Accept, the peaks the accepted phase explains leave
the query, and the table shows matches for the remaining peaks (accepted
references are excluded). Repeat until every peak is explained. Each Accept
is undone with <code>Ctrl+Z</code>.</li>
</ol>
<p><i>Reading the result.</i></p>
<ul>
<li>Peak positions: <b>Match %</b> is the share of the query's peak intensity
that the reference explains. <b>Score</b> is the geometric mean of that
share and of the share of the reference's own peaks (re-detected from its
data file) found in the query. 1 is perfect. The status line calls a best
score of 0.6 or more convincing, 0.4 to 0.6 possible (judge the overlay),
and below 0.4 nothing in the database really fits.</li>
<li>Similarity: a score of 1 means an identical shape. Hits from your library
are marked "my library".</li>
<li>Every hit shows the mineral's ideal formula and the reference's laser
wavelength. Double-click a hit (or click <b>Card / RRUFF page&hellip;</b>)
for its card: composition, measured chemistry, locality, source, laser, data
file, and a button to its page on rruff.info.</li>
<li><b>Show the query peaks</b> and <b>Show the candidates' peaks</b> switch
the peak marks on the plot.</li>
<li><b>Overlay its XRD pattern (CIF) in Raman</b> sends the matched mineral's
predicted XRD lines (AMCSD structure) to the Raman workspace.</li>
</ul>
<p><i>Your own reference library.</i> <b>Add query to my library&hellip;</b>
stores a spectrum you measured (name, laser &lambda;, source, notes).
<b>Manage library&hellip;</b> renames, removes, exports and imports entries.
The library travels with a database pack (Home).</p>
<p><i>Watch out.</i></p>
<ul>
<li>Relative intensities change with the laser wavelength: filter by your
wavelength and judge the overlay, not only the score.</li>
<li>RRUFF is a mineral database. A synthetic phase has no entry to find, only
analogues.</li>
<li>Nothing is labelled until you click Accept. <b>Clear</b> starts over on
this spectrum; accepted identifications stay recorded (<code>Ctrl+Z</code>
in the Library removes them).</li>
</ul>

<h2>Peak Fitting</h2>
<p><i>What it is for.</i> Decomposing one spectrum into peaks (components)
and reporting their positions, widths and areas with uncertainties.</p>
<p><i>What you need.</i> One spectrum in the Library, baseline-subtracted
first (Baseline, or Raman &rsaquo; Process).</p>
<ol>
<li>Choose the spectrum in <b>Select from imported</b>.</li>
<li>Add components, in any of three ways: toggle <b>Pick peaks on plot</b>
and click each peak apex; or open <b>Fit param.</b> and click
<b>Auto-find peaks</b>; or type them in the <b>Fit param.</b> table
(<b>+ Component</b>, <b>- Component</b>).</li>
<li>In the table, choose each component's <b>Shape</b>: G (Gaussian),
GL (pseudo-Voigt), V (true Voigt) or EMG (asymmetric, signed skew). Each
parameter has min / val / max bounds and a <b>Vary</b> box.</li>
<li>Click <b>Fit !</b>.</li>
<li>Read <b>Chi&sup2;</b>, <b>R&sup2;</b> and the residual, then open
<b>Quick report</b>.</li>
</ol>
<p><i>Useful table columns.</i> <b>FWHM=#</b> links a component's width to
another component's. <b>Name</b> labels a component (for example
"&nu;1 PO4"); names follow into the legend, reports and CSV exports. In
<b>Auto-find peaks</b>, the <b>detection limit (&times;&sigma;)</b> sets how
strong a candidate must be, in units of the noise: lower it to catch weak
peaks.</p>
<p><i>Reading the result.</i> <b>Quick report</b> and
<b>Report as&hellip;</b> give R&sup2;, each parameter with its &plusmn;1&sigma;
error, and the peak centroids. <b>Conf. intervals</b> runs rigorous F-test
profiling. <b>Export components&hellip;</b> writes the components as CSV;
<b>Export plot</b> saves the figure. <b>Reset params to snapshot</b> returns
to the values before the last fit.</p>
<p><i>Models.</i> <b>Save as model&hellip;</b> (in <b>Fit param.</b>) stores
the components; <b>Load model&hellip;</b> reads them back. Models are also
the recipes that <b>Multi-Fit</b> applies to many spectra at once. The
installed application keeps them in the <code>.prism/param_models</code>
folder of the user's home folder, where an update leaves them alone.</p>
<p><i>Classic or Origin-like.</i> <b>Classic</b> runs one complete
Levenberg-Marquardt fit. <b>Origin-like</b> is a faithful stepwise
Levenberg-Marquardt, the same behaviour as Origin's NLFit dialog: each
<b>Iterate:</b> button (1&times;, 2&times;, 5&times;, 10&times;) performs
that many damped parameter updates, so the curve can be watched as it moves;
<b>Step size:</b> applies only a fraction of each update;
<b>Fit until converged</b> repeats until the relative &chi;&sup2; change
drops below the tolerance (<b>&Delta;&chi;&sup2; tol:</b>).</p>
<p><i>Width convention (important).</i> The "FWHM" fields are
<i>half</i>-widths (HWHM): a historical convention, kept so that old saved
models stay valid. Double them when quoting a true FWHM.</p>

<h2>Multi-Fit</h2>
<p><i>What it is for.</i> Fitting the same peak model to many spectra at
once: a series, a map, a temperature run.</p>
<p><i>What you need.</i> A model saved in Peak Fitting (here called a
recipe), or one created here.</p>
<ol>
<li>Select the spectra under <b>Select spectra to batch-fit</b>.</li>
<li>Choose the <b>Recipe</b>. <b>New&hellip;</b> creates one,
<b>Edit&hellip;</b> changes it, <b>Refresh</b> re-reads the saved
recipes.</li>
<li>Optional: tick <b>Normalize</b>, and set a <b>Fit X range</b>.</li>
<li>Keep <b>Write results into per-spectrum fit params</b> ticked to find
each spectrum's own result when it is opened in Peak Fitting.</li>
<li>Click <b>Run batch fit</b>.</li>
</ol>
<p><i>Reading the result.</i> The table has one row per fitted component.
Click a row to preview that spectrum's fit. <b>Export results to
CSV&hellip;</b> saves the table. Widths are HWHM, as in Peak Fitting.</p>

<h2>Baseline</h2>
<p><i>What it is for.</i> Subtracting a background from one spectrum or from
many at once, with a preview.</p>
<ol>
<li>Select one spectrum, or several for a batch, in the list.</li>
<li>Choose the <b>Method</b>. arPLS is automatic and is the default; ALS is
similar. poly, unispline and rubberband are fitted through regions you
choose.</li>
<li>For poly, unispline and rubberband, give the <b>Baseline regions</b>:
type ranges such as <code>100-400; 1800-2600</code>, or toggle
<b>Add region by dragging</b> and sweep them on the plot. <b>Clear</b>
removes them all.</li>
<li><b>Preview</b> draws the raw spectrum, the baseline and the subtracted
result. Nothing is changed yet.</li>
<li><b>Apply &rarr; new spectrum (_bl)</b> writes the subtracted spectra to
the Library with a <code>_bl</code> suffix (undo: <code>Ctrl+Z</code>).</li>
</ol>
<p>The settings are remembered per spectrum.</p>
<p><i>Tip for glasses.</i> Broad bands need a stiff arPLS: use &lambda;
around <code>1e7</code>. At the usual 1e5 the baseline eats the band
itself. (Verified against the ISG pressure series: &lambda; = 1e7 beat a
hand-drawn baseline.)</p>

<h2>XRD ID</h2>
<p><i>What it is for.</i> Phase identification of a powder pattern by
QualX-style search-match, against card databases you register yourself.</p>
<p><i>What you need.</i> A pattern in the Library, and at least one
database. PRISM ships none: register any QualX-format <code>.sq</code> file
you have the rights to use, or a folder of your own CIFs.</p>
<p><i>Register databases (once).</i></p>
<ul>
<li><b>Add database&hellip;</b> registers one <code>.sq</code>;
<b>Add folder&hellip;</b> registers several at once. A QualX-format file is
indexed once locally (minutes for hundreds of thousands of cards, then
instant). A PRISM-format <code>.sq</code>, for example one shared by a
colleague, is used in place.</li>
<li><b>Add CIF folder&hellip;</b> turns a folder of CIFs into a database:
each structure's powder pattern (positions and intensities, so a centred
lattice contributes none of the reflections it extinguishes) is calculated
once and indexed like a card.</li>
<li>The ticks in <b>Databases (check = probe)</b> choose which databases a
search probes. Every hit says which database, source and card code it came
from.</li>
</ul>
<p><i>Search-match.</i></p>
<ol>
<li>Choose the <b>Query pattern</b>.</li>
<li>Click <b>Auto-find peaks</b> (or <b>Pick peaks on plot</b>, or type the
2&theta; positions in the peak list).</li>
<li>Check <b>&lambda; (&Aring;)</b> (default Cu K&alpha;1, 1.5406 &Aring;),
the match tolerance <b>tol (&deg;2&theta;)</b> and <b>shift &plusmn;</b>.</li>
<li>Optional but powerful: the <b>Chemistry filter</b>
(<b>contains all:</b> elements known to be present; <b>excludes:</b>
elements that cannot be) and the <b>Card filters</b> (crystal system, card
quality, space group).</li>
<li>Click <b>Search match</b>. Candidates are ranked by figure of merit and
drawn as stick patterns under the query (Shift- or Ctrl-click to compare
several).</li>
<li>Click <b>Accept selected phase</b> for a convincing candidate. Its peaks
leave the query and the rest is searched again. Repeat for mixtures;
<code>Ctrl+Z</code> undoes.</li>
</ol>
<p><i>Reading the result.</i></p>
<ul>
<li><b>FoM %</b> is intensity-weighted coverage both ways, weighted by how
closely each line lands. A phase whose strong lines are missing from the
pattern is penalised even if every query peak matches it.</li>
<li><b>&Delta;2&theta;</b> is the offset the card used, within
<b>shift &plusmn;</b>. When the whole list wants the same large shift, the
diffractometer (zero or displacement error) is the cause, not the
phases.</li>
<li>A &#9888; in <b>Matched</b> means the card's strongest in-range line is
not among the query peaks.</li>
<li>The <b>Accepted phases</b> tab is the ledger: <b>Remove selected
phase</b> withdraws one (its peaks return to the search), and
<b>Export CIFs for Rietveld&hellip;</b> collects the structures for a
refinement.</li>
<li><b>Check Raman-identified phases here</b> overlays the XRD lines of every
phase accepted in Raman ID. The <b>Card browser</b> tab looks up any card by
name, mineral or formula.</li>
</ul>
<p><i>Peak finding.</i> <b>Auto-find peaks</b> removes the background first
and reads its detection limit (<b>limit &times;&sigma;</b>) in &sigma; of the
LOCAL noise. Counting noise scales as &radic;counts, so it is several times
larger on an amorphous halo than at high angle; a single global threshold
turns that halo into dozens of false reflections. The default is 4&sigma;
(measured: 3&sigma; left about 9 spurious peaks per pattern, 4&sigma; left
1.4, for 0.1&#37; of the real ones). <b>Peak search options&hellip;</b>
exposes the rest (noise window, background width, smoothing, minimum peak
separation, the K&alpha;2 test, a 2&theta; search range, an edge margin, the
peak cap), applied live and remembered between sessions.
<b>show threshold</b> draws the background and the detection limit, so a
found or missed peak can be explained by looking.</p>
<p><i>Database rights.</i> Respect the licence of every database you
register. Share a converted file only with people covered by the same
rights.</p>

<h2>HT-XRD</h2>
<p><i>What it is for.</i> Following a temperature series of XRD patterns:
waterfall, maps, and tracking of each reflection across the series.</p>
<p><i>What you need.</i> A folder of patterns. Temperatures are read from
<code>.rasx</code> metadata or, for files without temperature metadata, from
a Jana-style filename template such as <code>scan_???.xy</code>.</p>
<ol>
<li>If the files carry no temperature, fill in the <b>Filename template</b>
first (otherwise the series is ordered by index, and the status line
warns).</li>
<li>Click <b>Import folder&hellip;</b> (or <b>Import files&hellip;</b>).</li>
<li><b>Waterfall</b> tab: the patterns coloured by temperature
(<b>Waterfall shift &times;</b>, <b>Normalize</b>).</li>
<li><b>Maps</b> tab: a heatmap (linear, log, sqrt or power colour scale), a
difference map or difference waterfall against a reference pattern
(<b>Diff. reference</b>: "first", an index or a temperature), or a 3D
surface; a time axis from the <b>Heating rate (&deg;C/min)</b>; dashed peak
guides (<b>Guides</b>: <code>{slice:2&theta;; slice:2&theta;}</code>
anchors, interpolated).</li>
<li>Track the peaks (see below). Results appear in the <b>Peak tracking</b>
tab; <b>Export tracking results to CSV&hellip;</b> saves them.</li>
</ol>
<p><i>Three ways to track a peak.</i></p>
<ol>
<li><b>Pick track guide</b> on the waterfall: click the same peak at two or
more temperatures (bottom and top, say), then <b>Track picked guide</b>
follows it along that line within <b>&plusmn; window (&deg;2&theta;)</b>.
One click at an intermediate temperature also works, for a peak that
appears or dies.</li>
<li><b>Auto-track all peaks</b> finds every peak of the first pattern and
tracks them all; the generated windows appear in the windows field for
editing.</li>
<li>Typed windows, for example <code>28.5-29.5 @ 28.98; 31-32</code>, then
<b>Track peaks across series</b>. The <code>@</code> anchor picks WHICH peak
to track when a window holds more than one.</li>
</ol>
<p><i>Reading the result.</i> In every mode the fit is seeded from the
previous pattern (<b>Seed from previous</b>), so it follows a drifting peak
instead of jumping to a stronger neighbour. A peak weaker than the
<b>Absence &sigma;</b> noise threshold is reported as absent instead of a
garbage fit. Vanished and appeared peaks are flagged as transition
signatures, alongside fit-quality anomalies.</p>

<h2>XAS</h2>
<p><i>What it is for.</i> XANES and EXAFS: from raw scans to normalised
&mu;(E), &chi;(k) and its Fourier transform, then averaging,
linear-combination fitting and export to Athena.</p>
<p><i>What you need.</i> EasyXAFS ZIP files (I0 / It channels), CSV files or
an Athena <code>.prj</code> project, imported with the workspace's own
buttons <b>ZIP&hellip;</b>, <b>CSV&hellip;</b> and <b>.prj&hellip;</b>.
Normalisation and EXAFS need Larch (see Troubleshooting); importing a
<code>.prj</code> does not.</p>
<p><i>The tabs follow the workflow, left to right.</i></p>
<ol>
<li><b>Pre-processing</b>: smoothing; energy correction from the Bragg angle
(<b>A: Bragg+Linear</b>, <b>B: Bragg only</b>); scan-drift alignment by tie
points (<b>C: Feature alignment (click)</b>: <b>Pick pair</b>, then click the
same feature BEFORE and AFTER).</li>
<li><b>&mu;(E) Builder</b>: choose the <b>I0 selection</b> and the It spectra,
ln or log10, optional <b>Deglitch</b>, then
<b>Compute &mu; &rarr; new objects</b>.</li>
<li><b>Normalization / EXAFS</b>: choose the <b>E0 method</b> and the
pre-edge (pre1, pre2) and post-edge (norm1, norm2) ranges, then
<b>Normalize selected &mu; &rarr; new objects</b>; for EXAFS,
<b>Compute &chi;(k) + FT &rarr; new objects</b> (rbkg, k range, k-weight,
window).</li>
<li><b>Analysis</b>: <b>Average selected &rarr; new object</b> for repeat
scans, <b>Sum selected &rarr; new object</b> for partial acquisitions,
<b>Difference (1st &minus; 2nd selected) &rarr; new object</b>, and
<b>PCA across selected (species count)</b>.</li>
<li><b>LCF</b>: linear-combination fitting of target spectra against
reference standards, over every combination of references within a
component-count range; <b>Run batch LCF</b>, then
<b>Generate report&hellip;</b>.</li>
<li><b>Tools</b>: assign the element and edge to selected spectra
(optionally setting E0 to the tabulated edge energy).</li>
<li><b>Export</b>: Athena column file (<code>.dat</code>) or Athena project
(<code>.prj</code>).</li>
<li><b>Sample mass</b>: the Hephaestus calculator, for preparing a pellet
(below).</li>
</ol>
<p><i>Sample mass.</i> Paste an oxide composition (mol% or wt%) or a
formula, choose the element, edge and pellet diameter, then
<b>Compute sample mass</b>: the masses for a total &mu;t = 1 and 2.5 and for
an edge step &Delta;&mu;t = 1 in a pellet of that diameter.</p>
<p><i>Watch out.</i> Smooth only to find E0 (<b>Smooth for E0/derivative
only</b>), never the data you quantify. For LCF, tick <b>Align references to
target e0 before fitting</b>: an energy misalignment shows up as a sharp
residual at the edge and an unphysical weight on a reference.</p>

<h2>DTA / Thermal</h2>
<p><i>What it is for.</i> The glass transition (Tg) of a DTA or DSC scan,
peak areas and peak temperatures, the furnace program of a run, and kinetics
from several heating rates (Lasocka, Kissinger and others).</p>
<p><i>What you need.</i> A thermal-analysis text export. TA Instruments SDT /
DSC <code>.txt</code> exports are read with their header, so the programmed
method comes with the data. Any table with a temperature column and a signal
column also works, through the Library.</p>
<ol>
<li>Open the file: <b>Open&hellip;</b> in the bar at the top of the page, drop
it on the page, or import it in the Library and pick it in the <b>File</b>
list.</li>
<li>In the <b>Scan</b> list, pick one heating ramp. A cyclic or multi-step run
is split into segments (heat, cool, hold), and a Tg is measured on one
segment.</li>
<li>On the <b>Tg</b> tab, set the <b>Window</b> around the step: type the two
temperatures, or press <b>Select on plot</b> and drag across the step.</li>
<li>Press <b>Compute Tg</b>.</li>
<li>Save the result from the <b>Export</b> tab: one CSV row, the figure as
PNG, every segment of the file, or a batch of files.</li>
</ol>
<p><i>Reading the result.</i> The large line gives Tg for the selected
method, followed by "ok" or "check below". All three methods (parallel
tangent, double tangent, |dY| max) and every check are listed under it. A
"check" is a reason to look again, not an error: the value is still given.</p>
<p><i>The plot.</i> Drag across a region of the plot to zoom in on it;
double-click to see the whole curve again.</p>
<p><i>Watch out.</i> The two tangent methods give an onset; <b>|dY| max</b>
gives the inflection, which is systematically higher. State which one is
quoted. The page starts in Easy mode; tick <b>Advanced</b> (top right, or
Ctrl+Shift+A) for the expert settings. The <b>Guide</b> button opens the full
Thermal guide beside the work.</p>

<h2>SAXS/WAXS</h2>
<p><i>What it is for.</i> Small- and wide-angle scattering: from raw 2D
frames or 1D curves to model-free descriptors, physical fits and
publication figures.</p>
<p><i>What you need.</i> 1D curves (two- or three-column files, or
named-column tables with q, I, sigma and optionally dQ (resolution), a
statistical sigma and flags), or the raw 2D frames of a beamstopless
instrument.</p>
<p><i>The tabs.</i></p>
<ol>
<li><b>Curves</b>: <b>Import curve(s)&hellip;</b>;
<b>Send selected to Library</b> shares a curve with the other
workspaces.</li>
<li><b>Reduction</b>: choose the <b>Sample</b> and the <b>Empty</b>
capillary, the <b>Scale mode</b> (manual, auto, transmission or
physics-based), then <b>Subtract empty &rarr; corrected curve</b>. Inspect
the corrected curve before analysing it.</li>
<li><b>Analysis</b>: choose a <b>Curve</b> and a <b>q range</b> (blank =
detected automatically), then <b>Guinier</b> (Rg), <b>Porod</b> (generalised
Porod slope + background) or <b>Peak</b> (pseudo-Bragg peak).</li>
<li><b>WAXS</b>: <b>Auto-find + fit peaks</b> fits pseudo-Voigt peaks and
reports d-spacings and a crystallinity index.</li>
<li><b>Frames</b>: reduces the raw 2D frames of a beamstopless instrument:
inventory, refined beam centres, pairing with the empties, sector reduction
with loading classes (<b>Scan frames</b>, then <b>Reduce all pairs</b>).</li>
<li><b>Fit</b>: the physical fitting workflow. The base is a grain power law
+ a high-q term; a model-free gate against a reference curve decides
whether a structure exists; then spheres (absolute, with a contrast),
Teubner-Strey, Debye and unified levels are compared by BIC under explicit
physical rules.</li>
<li><b>Series figures</b>: publication figures and tables from a series
table.</li>
</ol>
<p><i>Watch out.</i> Guinier is valid only for qRg below about 1.3: the
report prints qRg max, and it should be read. The same chain runs without
the interface from one JSON project file
(<code>scripts/saxs_pipeline.py</code>); details in the SAXS/WAXS module
guide and in docs/SAXS_FITTING.md.</p>

<h2>Glass</h2>
<p><i>What it is for.</i> Properties calculated from a glass
composition.</p>
<ol>
<li>Paste a composition table (header = oxides, one row per sample, optional
name column), or click <b>Load CSV&hellip;</b>.</li>
<li>Choose the <b>basis</b>: mol or wt.</li>
<li>Click <b>Optical basicity &Lambda;</b>: oxygen-weighted Duffy mixing with
the recommended per-oxide values of Rodriguez &amp; McCloy (PNNL-20184,
Table B.1).</li>
<li>Or click <b>GlassNet predict</b> (optionally filter the properties, e.g.
Tg, density): Tg, viscosity, density, refractive index and about 80 more
(Cassar 2023, trained on SciGlass).</li>
<li><b>Export results CSV&hellip;</b> saves the table.</li>
</ol>
<p><i>Watch out.</i> GlassNet values are estimates to validate, not
measurements. Compare them against SciGlass, INTERGLAD or
glassproperties.com. <b>GlassNet predict</b> is greyed out when the optional
glasspy package is not installed (see Troubleshooting).</p>

<h2>Calculations</h2>
<p><i>What it is for.</i> Every operation on spectra in one place, for any
technique.</p>
<ol>
<li>Select the spectra in the list. <i>Selection order matters</i>: the
first-selected spectrum is A (or the LCF target).</li>
<li>Choose the <b>Operation</b> and fill in its parameters.
<b>Pick on plot</b> fills position parameters from clicks.</li>
<li><b>Preview</b> shows the inputs faint and the result bold.</li>
<li><b>Apply &rarr; Library</b> adds the result as a new spectrum
(undo: <code>Ctrl+Z</code>).</li>
</ol>
<p><i>Operations available.</i></p>
<ul>
<li>Between spectra: add, subtract, multiply, divide, average, weighted sum,
median of spectra, MSC against a reference, and <i>modulated addition</i>
(A + w(x)&middot;B with a constant, linear-ramp or Gaussian envelope).</li>
<li>Per spectrum: scale and offset; normalisation (max, area, min-max, a
value at x&#8320;); log, ln, exp, &radic;, power, reciprocal, |y|; x shift and
x scale; crop; resample; smoothing (Savitzky-Golay, moving average, median);
cosmic-ray despiking; Savitzky-Golay derivatives (1st to 4th); cumulative
integral.</li>
<li>Raman tools: subtract a range mean (offset baseline), remove a peak
(interpolate across it), SNV; x-axis unit conversion between wavelength,
wavenumber, Raman shift (give the laser &lambda;) and photon energy, with an
optional Jacobian; x-axis calibration against reference lines
("measured -&gt; reference" pairs, polynomial order of your choice,
residuals reported).</li>
<li>Analysis: linear-combination fitting (target &asymp; &Sigma;
c&#7522;&middot;ref&#7522;, free or non-negative coefficients, with R&sup2;
and percentages), summary statistics, and clustering of a series (KMeans
or hierarchical, with a PCA scatter coloured by cluster, per-cluster mean
spectra and an assignment table).</li>
</ul>

<h2>Figures</h2>
<p><i>What it is for.</i> Publication figures, built once and exported at
the journal's exact size.</p>
<ul>
<li><b>XY builder</b>: <b>Add selected as layer(s)</b> stacks Library
spectra as layers. Each layer has its own type (line, scatter, line +
symbols, sticks, filled area, bars, steps), colour, vertical offset, panel
and y axis (left or right). Choose the panel grid
(<b>Panels rows&times;cols</b>), a <b>Preset</b> (Publication,
Presentation, Poster), log axes, then <b>Render</b>. <b>Export&hellip;</b>
writes PNG, SVG, PDF or TIFF at an exact size (<b>W&times;H (cm)</b>) and
<b>dpi</b>.</li>
<li><i>CIF stick overlays</i> (in the XY builder): <b>Add CIF(s)&hellip;</b>
adds reference phases from structure files as the row of short bars under
the data that a Rietveld plot uses. Each phase gets its own band, as bars
(intensity-scaled), ticks (equal-height reflection markers) or overlay (over
the data), with editable colour, panel and row height, and optional
<b>hkl labels</b> on the strongest reflections. Positions and heights are
calculated from each structure at the <b>&lambda; (&Aring;)</b> you set, so
extinct reflections are absent and a bar's height means something.</li>
<li><b>2D / Series</b>: heatmap, filled or line contours, 3D waterfall.</li>
<li><b>Table plots</b>: histogram, box, violin, correlation matrix or
scatter from a CSV table.</li>
<li><b>Point fitting</b>: Origin's classic models (linear, polynomials,
exponential decay and growth, power law, logarithmic, Boltzmann sigmoid,
Gaussian, Lorentzian, Arrhenius) with parameters &plusmn;1&sigma; and
R&sup2;.</li>
<li><b>Ternary</b>: composition triangles from a CSV table, optionally
coloured by a value column.</li>
<li><b>Raman &harr; XRD</b>: the cross-technique figure: the Raman spectrum
with its accepted Raman ID phases, above the XRD pattern with each accepted
phase's reference stick pattern.</li>
</ul>

<h2>Troubleshooting</h2>
<ul>
<li><i>A workspace is missing from the left rail.</i> Its module is switched
off: <b>Settings &rsaquo; Modules&hellip;</b> (or
<b>Settings &rsaquo; Module switches</b>).</li>
<li><i>A file is not recognised, or the wrong column is plotted.</i> Use
<b>Custom import&hellip;</b> (<code>Ctrl+I</code>) and choose the parser and
the X / Y columns yourself.</li>
<li><i>XAS normalisation or EXAFS says that Larch is required.</i> The
installed app (Windows installer, macOS app) does not include Larch
(xraylarch). Run PRISM from a
Python install with <code>requirements-xas.txt</code> (see the README). The
same applies to <b>GlassNet predict</b> (glasspy).</li>
<li><i>Raman ID says "RRUFF database not loaded yet."</i> Click
<b>Download RRUFF database&hellip;</b>, or install a database pack from
another computer (Home).</li>
<li><i>XRD ID finds nothing.</i> Check that at least one database is
registered and ticked in <b>Databases (check = probe)</b>.</li>
<li><i>Peak widths are half the literature values.</i> The "FWHM" fields of
Peak Fitting and Multi-Fit are HWHM: double them.</li>
<li><i>The Raman shift axis is wrong.</i> Set the laser wavelength
(<b>Properties&hellip;</b>) and the unit of the measured data
(<b>Plot settings&hellip;</b> &rsaquo; <b>Data x unit</b>).</li>
<li><i>The first launch is slow.</i> Windows scans the new files once; later
launches take a few seconds.</li>
<li><i>PRISM does not start (Windows).</i> In a command prompt in the
installation folder, run <code>PRISM.exe --distcheck</code>. It opens every
workspace off-screen and writes <code>prism_distcheck.log</code> next to the
exe.</li>
</ul>

<h2>Glossary</h2>
<ul>
<li><i>Library</i>: the list of every spectrum in the session. Workspaces
read from it and write derived spectra back to it.</li>
<li><i>Module</i>: a group of workspaces (Raman, Fitting, XRD, XAS, Thermal,
Processing, Figures, SAXS/WAXS, Glass) switched on or off in
<b>Settings &rsaquo; Modules&hellip;</b>.</li>
<li><i>arPLS / ALS</i>: asymmetric least-squares baselines. &lambda; sets
the stiffness: larger &lambda;, smoother baseline.</li>
<li><i>Component</i>: one peak of a fit model (shape, centre, width,
amplitude).</li>
<li><i>Model / recipe</i>: a saved set of components (JSON), reused by Peak
Fitting and Multi-Fit.</li>
<li><i>FWHM / HWHM</i>: full / half width at half maximum. PRISM's fit
fields labelled "FWHM" hold the HWHM.</li>
<li><i>&sigma; (detection limit)</i>: a peak must exceed this many times the
noise to be found.</li>
<li><i>FoM</i>: figure of merit of an XRD search-match candidate.</li>
<li><i>K&alpha;2</i>: the weaker satellite line of a Cu K&alpha; tube, just
above each K&alpha;1 reflection in 2&theta;.</li>
<li><i>SNV / MSC</i>: standard normal variate and multiplicative scatter
correction, two scatter corrections.</li>
<li><i>LCF</i>: linear-combination fitting: a target spectrum as a weighted
sum of reference spectra.</li>
<li><i>PCA</i>: principal component analysis; in XAS, an estimate of the
number of species in a set of spectra.</li>
<li><i>&mu;t, &Delta;&mu;t</i>: total absorption and edge step of an XAS
sample (thickness in units of 1/&mu;).</li>
<li><i>E0</i>: the absorption-edge energy used to normalise an XAS
spectrum.</li>
<li><i>Rg, qRg</i>: radius of gyration from a Guinier fit, and the product
that limits its validity (qRg below about 1.3).</li>
<li><i>Porod slope</i>: the high-q power-law exponent of a SAXS curve.</li>
<li><i>BIC</i>: Bayesian information criterion, used to compare SAXS models
with different numbers of parameters.</li>
<li><i>Tg</i>: glass transition temperature.</li>
<li><i>Segment</i>: one ramp or hold of a thermal program.</li>
<li><i>Optical basicity &Lambda;</i>: an electron-donor scale of an oxide
glass, computed from its composition.</li>
</ul>

<h2>Keyboard shortcuts</h2>
<p><code>Ctrl+O</code> import files &middot; <code>Ctrl+I</code> custom import
&middot; <code>Ctrl+Shift+V</code> paste data &middot; <code>Ctrl+E</code>
export selected as text &middot; <code>Ctrl+S</code> save project &middot;
<code>Ctrl+Shift+O</code> open project &middot; <code>Ctrl+Z</code> undo
&middot; <code>Ctrl+Q</code> quit &middot; <code>F1</code> this guide.
The <b>View</b> menu holds <b>Dark mode</b> and the
<b>Python console</b> (the live app objects are in scope).</p>
"""

ABOUT_HTML = f"""
<h2>{APP_NAME} {APP_VERSION}</h2>
<p><i>{APP_TAGLINE}</i></p>
<p>Import, process, and analyze scientific spectra: Raman, XAS/XANES/EXAFS,
DTA/DSC/TGA, XRD (including phase identification and high-temperature
series), SAXS.</p>
<p>Source: <code>github.com/sams808/PRISM</code></p>
<h3>Please cite the reference databases that contribute to your work</h3>
<p><b>RRUFF</b> (Raman reference spectra): Lafuente B, Downs R T, Yang H,
Stone N (2015) "The power of databases: the RRUFF project." In: Highlights
in Mineralogical Crystallography, pp 1–30. Also acknowledge each matched
sample's owner/source shown in the Raman ID workspace.</p>
<p><b>AMCSD</b> (crystal structures used for XRD overlays): Downs R T,
Hall-Wallace M (2003) "The American Mineralogist Crystal Structure
Database." American Mineralogist 88, 247–250.</p>
<p style='font-size:8pt; color:#888'>© 2026 NOME Group, Washington State University.
Licensed under the MIT License — see LICENSE.</p>
<h3>Built on</h3>
<p>numpy · scipy · pandas · matplotlib · lmfit · rampy · scikit-learn ·
PySide6 · xraylarch (optional, XAS)</p>
"""


class HelpDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None, *, html: str = HELP_HTML, title: str = "Quick-start guide"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(760, 620)
        layout = QVBoxLayout(self)
        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        self.browser.setHtml(html)
        layout.addWidget(self.browser)


# Per-module in-depth guides (Help > Module guides). Deliberately verbose --
# these are the training documents for new group members.
def _guide(title, body):
    return "<h1>" + title + "</h1>" + body


MODULE_GUIDES = {
    "Raman": _guide("Raman module", """
<p>The Raman module has two workspaces: <b>Raman</b>, the workbench where
spectra are plotted, processed, measured and exported, and <b>Raman ID</b>,
which identifies minerals against RRUFF and your own reference library.
Peak fitting is in the Fitting module (<b>Peak Fitting</b>,
<b>Multi-Fit</b>); the <b>Raman station</b> preset switches on both
modules, with Processing and Figures.</p>
<h2>What you need</h2>
<ul>
<li>Spectra in any recognised format: Thermo OMNIC <code>.spa</code> and
<code>.mapx</code>, plain text or CSV, JCAMP-DX. A file that is not
recognised goes through <b>Custom import&hellip;</b>.</li>
<li>The laser wavelength of each spectrum (right-click &rsaquo;
<b>Properties&hellip;</b>), for unit conversion and database filters.</li>
<li>For identification: the RRUFF database, downloaded once with
<b>Download RRUFF database&hellip;</b> in Raman ID.</li>
</ul>
<h2>Step by step: from raw spectrum to result</h2>
<ol>
<li>Import the spectra (Library, or Raman &rsaquo; <b>Spectra</b> &rsaquo;
<b>Files&hellip;</b>).</li>
<li>Remove cosmic-ray spikes: <b>Process</b> &rsaquo; <b>Remove spikes</b>.
<b>Pick&hellip;</b> forces the removal of spikes you click.</li>
<li>Subtract the baseline: <b>Process</b> &rsaquo; <b>Advanced baseline</b>
(or the Baseline workspace). For broad glass bands use arPLS with &lambda;
&asymp; 1e7: at 1e5 the baseline eats the band. Check with <b>Preview</b>
before <b>Apply</b>.</li>
<li>Normalise if spectra are compared: <b>Process</b> &rsaquo;
<b>Normalize</b>.</li>
<li>Identify: <b>Identify</b> &rsaquo; <b>Search in Raman ID</b>. Find the
peaks, filter the database by your laser &lambda; and sample type, then judge
the overlay yourself: the ranking assists, the decision is yours. Accept
phase by phase for mixtures; every Accept is undone with
<code>Ctrl+Z</code> and excluded from the next search.</li>
<li>Fit: <b>Analyze</b> &rsaquo; <b>Fit peaks (Peak Fitting)</b>. Choose
components by clicking apexes, by auto-find or in the table. Shapes are
G / GL / V / EMG; widths are HWHM (double them for a true FWHM). Save the
model to reuse it in Multi-Fit.</li>
<li>Export: the <b>Export</b> tab, or build the figure in Figures.</li>
</ol>
<p>A processing chain used often can be recorded once: <b>Add to
sequence</b> in each operation panel, then run the <b>Sequence</b>
<b>On a folder&hellip;</b> of new files.</p>
<h2>Reading the result</h2>
<ul>
<li><b>Peaks &amp; FWHM</b> (Analyze) gives position, height, FWHM (at half
prominence) and area of every peak. This width is a full width, measured on
the data; it is not the HWHM of a fitted component.</li>
<li>Raman ID, peak positions: <b>Match %</b> is the share of the query's
peak intensity a reference explains; <b>Score</b> combines it with the share
of the reference's own peaks found in the query. 1 is perfect; below about
0.4 nothing in the database fits.</li>
<li>Raman ID, similarity: 1 means an identical shape.</li>
<li>Peak Fitting: R&sup2;, &plusmn;1&sigma; errors and centroids in the
report; <b>Conf. intervals</b> for rigorous F-test profiling.</li>
</ul>
<h2>Common problems</h2>
<ul>
<li>Compare intensities only within one laser wavelength: resonance changes
relative heights between 532 and 785 nm.</li>
<li>Cosmic-ray spikes bias fits: despike first.</li>
<li>A fit with R&sup2; &gt; 0.99 and absurd widths means overlapping
components: link widths (<b>FWHM=#</b>) or fix &eta; (untick its
<b>Vary</b>).</li>
<li>The Raman shift axis is wrong: set the laser wavelength
(<b>Properties&hellip;</b>) and the unit of the data (<b>Plot
settings&hellip;</b> &rsaquo; <b>Data x unit</b>).</li>
<li>A map with thousands of pixels fills the list: type part of the name in
the filter box above the list.</li>
<li>A synthetic phase is never found: RRUFF is a mineral database and holds
only analogues.</li>
</ul>
<h2>In depth</h2>
<p><i>Similarity search.</i> The Pearson correlation (or a normalised
Euclidean distance) of the whole query against each reference on a common
grid, raw, smoothed, or as first or second derivatives (derivatives remove a
fluorescence slope), optionally inside an x range. The sources are RRUFF's
measured spectra (after the database filters) and your own library.</p>
<p><i>Peak-position search.</i> Candidates are scored by an
intensity-weighted, two-sided peak agreement: the share of the query's peak
intensity the reference explains, and the share of the reference's own
peaks (re-detected from its data file) found in the query; the score is the
geometric mean of the two. The laser filter matches within &plusmn;2 nm.</p>
<p><i>Coming from Spectragryph.</i> The peak list with FWHM and areas,
automated peak labels, the multi-spectrum cursor, line and point styles,
legend placement, clipboard copy and paste, drag-and-drop import, simple and
advanced baselines, normalisations, smoothing, despiking, peak removal,
cut-off, SNV / MSC, arithmetic and scaled subtraction, averaging and median,
Raman shift &harr; wavelength conversion, x calibration against reference
lines, derivatives to the 4th order, similarity search with hit lists,
mixture analysis (LCF), peak fitting and processing sequences all have an
equivalent here. Not available: Spectragryph's own <code>.sgd</code> /
<code>.spc</code> file formats, the spectroscope view, concentration from
Lambert-Beer, film thickness and hardware acquisition.</p>"""),
    "XRD": _guide("XRD module", """
<p>The XRD module has two workspaces. <b>XRD ID</b> is a QualX-style
search-match over card databases you register yourself; PRISM ships none.
<b>HT-XRD</b> follows a temperature series of patterns.</p>
<h2>What you need</h2>
<ul>
<li>A powder pattern in the Library (plain XY, Rigaku <code>.rasx</code>,
&hellip;).</li>
<li>At least one database: any QualX-format <code>.sq</code> you have the
rights to use, or a folder of your own CIFs.</li>
<li>For HT-XRD: a folder of patterns with temperatures in their metadata or
in their file names.</li>
</ul>
<h2>Step by step: register databases (once)</h2>
<ol>
<li><b>Add database&hellip;</b> registers one <code>.sq</code>
(<b>Add folder&hellip;</b> scans a folder). A QualX-format file is indexed
once locally: minutes for hundreds of thousands of cards, then instant. A
PRISM-format <code>.sq</code> is used in place.</li>
<li><b>Add CIF folder&hellip;</b> turns your own structure files into a
database: every <code>.cif</code> under the folder (subfolders included) has
its powder pattern calculated from the structure and indexed like a card.
Intensities come from the structure factor, so systematically absent
reflections are absent rather than listed. Re-add the same folder after
dropping new files in it to recalculate it.</li>
<li>The ticks in <b>Databases (check = probe)</b> choose which databases
each search probes; every hit shows its source and card code. Identical
cards carried by several databases are shown once.</li>
<li>Respect each database's licence: share converted files only with people
covered by the same rights under which it was downloaded.</li>
</ol>
<h2>Step by step: search-match</h2>
<ol>
<li>Choose the <b>Query pattern</b> and click <b>Auto-find peaks</b> (or
type the 2&theta; peaks). Check <b>&lambda; (&Aring;)</b>: the default is
Cu K&alpha;1, 1.5406 &Aring;.</li>
<li>Restrict the chemistry: <b>contains all:</b> with the elements known to
be present, <b>excludes:</b> with those that cannot be. This is the biggest
help to the ranking.</li>
<li>Narrow with the <b>Card filters</b> when the crystallography is known:
crystal system and card quality are check-lists; the space-group field
matches by substring.</li>
<li>Click <b>Search match</b>.</li>
<li>Click <b>Accept selected phase</b> for each convincing phase. The
accepted phase's reference bars stay on the plot (muted colour), the query
peaks it explains turn grey, and the remainder is searched again. Repeat
until everything is explained. <b>Clear</b> starts the session over and
withdraws the accepted phases with it; <code>Ctrl+Z</code> in the Library
brings them back.</li>
</ol>
<h2>Reading the result</h2>
<ul>
<li><b>FoM %</b> is intensity-weighted coverage both ways: a phase whose
strong lines are absent from your pattern is penalised even if every one of
your peaks matches it.</li>
<li><b>&Delta;2&theta;</b>: <b>shift &plusmn;</b> lets each card slide by up
to that many &deg;2&theta; before scoring, the zero or displacement error that
shifts every line the same way. The offset each card used is in this column.
A whole result list wanting the same large shift points to the
diffractometer, not to the phases.</li>
<li>A &#9888; on the <b>Matched</b> count means the card's strongest
in-range line is NOT among your peaks: the one disqualifier a healthy FoM
can hide.</li>
</ul>
<h2>Common problems</h2>
<ul>
<li>Dozens of "peaks" on an amorphous halo: keep the background subtraction
and the local noise on (the defaults), and keep the limit at 4&sigma;.</li>
<li>A visible shoulder is not found, or a bump becomes a peak: tick
<b>show threshold</b> and look at where the curve crosses the detection
limit.</li>
<li>Every candidate needs the same large &Delta;2&theta;: correct the
sample displacement or zero error of the measurement first.</li>
<li>No hit at all: check that a database is ticked, and that the chemistry
filter does not exclude the right answer.</li>
</ul>
<h2>In depth</h2>
<p><i>Peak finding.</i> <b>Auto-find peaks</b> is specific to XRD, not the
generic curvature finder: the background (amorphous halo, air scatter,
fluorescence) is estimated and removed FIRST, centres are refined below the
step size, and K&alpha;2 satellites are identified from &lambda; and dropped
instead of entering the search as extra reflections. Peak intensities are
background-subtracted too, so the figure of merit is not skewed by whatever
sits under the low-angle peaks.</p>
<p>The detection limit is read in &sigma; of the LOCAL noise. Counting noise
scales as &radic;counts, so it is several times larger on top of an
amorphous halo than out at high angle; measuring it in a sliding window is
what makes "4&sigma;" mean the same thing across the whole scan. With a
single global &sigma;, the noise riding on a halo comes back as dozens of
"reflections". The default limit is 4&sigma;: measured over 110 simulated
patterns built from real structures, 3&sigma; left about 9 spurious peaks
per pattern and 4&sigma; left 1.4, at a cost of 0.1&#37; of the genuine
ones.</p>
<p><b>Peak search options&hellip;</b> opens the rest: how the noise is
measured and over what window, the SNIP background width (blank = estimated
from this pattern's own peak widths), the smoothing width and the minimum
separation of two peaks, the K&alpha;2 position tolerance and intensity
bound, a 2&theta; range to search in, an edge margin, and the cap on how
many peaks are reported. The dialog stays open, so a setting can be changed,
applied (<b>Apply and re-find</b>) and judged against the plot; the setup is
remembered between sessions. <b>show threshold</b> draws the estimated
background and the detection limit over the pattern: a peak is found when
it clears the upper curve.</p>
<p><i>Accepted phases and Rietveld.</i> The <b>Accepted phases</b> tab lists
what has been identified on the selected pattern, and survives a restart or
a reopened project (the card is looked up again from the source and code
stored on the spectrum). <b>Remove selected phase</b> withdraws one
identification: it leaves the record and the overlay, and the peaks it
explained go back into the search box. <b>Export CIFs for
Rietveld&hellip;</b> collects each accepted phase's structure into one
folder with a <code>phases.csv</code> index, ready to load as starting
models in GSAS-II, FullProf, TOPAS or Profex. A phase matched against your
own CIF folder exports THAT file. A COD-derived card is fetched by its COD
number (<b>download missing from COD</b>; cached, so a repeat export is
offline) or taken from a local mirror (<b>Local CIF mirror:</b>). A card
that is only a d&ndash;I line list has no atomic coordinates: no CIF exists
for it, and the export says so per phase instead of quietly writing fewer
files than asked for.</p>
<p><i>HT-XRD.</i> Waterfall plus <b>Maps</b>: a heatmap with log or sqrt
scaling reveals weak reflections; the difference map against a reference
slice localises transitions. Track a peak by clicking the same reflection at
two temperatures on the waterfall (<b>Pick track guide</b>, then
<b>Track picked guide</b>). Absence detection (<b>Absence &sigma;</b>)
reports where a peak genuinely vanishes instead of fitting noise; the
vanished and appeared flags are the transition candidates.</p>
<p><i>Cross-check with Raman.</i> <b>Check Raman-identified phases
here</b> overlays the XRD reference lines of everything accepted in Raman
ID. Agreement between the two techniques is strong evidence; disagreement
usually means an amorphous phase (Raman-visible, XRD-silent) or trace
crystallites (the reverse).</p>"""),
    "XAS": _guide("XAS module", """
<p>The XAS workspace takes XANES and EXAFS data from raw scans to
normalised &mu;(E), &chi;(k) and its Fourier transform, then to averages,
linear-combination fits and Athena files. The tabs follow the workflow from
left to right.</p>
<h2>What you need</h2>
<ul>
<li>EasyXAFS ZIP files (I0 / It channels), CSV files or an Athena
<code>.prj</code> project, imported with <b>ZIP&hellip;</b>,
<b>CSV&hellip;</b> or <b>.prj&hellip;</b>. Importing a <code>.prj</code>
needs no Larch.</li>
<li>For normalisation and EXAFS: Larch (xraylarch). It is not in the
installed app (Windows installer, macOS app); run PRISM from a Python
install with
<code>requirements-xas.txt</code>.</li>
</ul>
<h2>Step by step</h2>
<ol>
<li><b>Pre-processing</b>: smoothing, Bragg-angle energy correction
(<b>A: Bragg+Linear</b>, <b>B: Bragg only</b>), and tie-point alignment for
scan drift (<b>C: Feature alignment (click)</b>: <b>Pick pair</b>, then
click matching features BEFORE and AFTER).</li>
<li><b>&mu;(E) Builder</b>: &mu; = ln(I0/It) (or log10). Tick
<b>Deglitch</b>: with z &asymp; 6 it removes monochromator glitches without
touching the EXAFS oscillations. <b>Preview &mu;</b>, then
<b>Compute &mu; &rarr; new objects</b>.</li>
<li><b>Normalization / EXAFS</b>: choose the <b>E0 method</b> (larch, deriv
or manual), the pre-edge range (pre1, pre2) and the post-edge range (norm1,
norm2), then <b>Normalize selected &mu; &rarr; new objects</b>. For EXAFS,
set rbkg (about 1.0), the k range, the k-weight (2 is the usual glass
choice) and the window, then <b>Compute &chi;(k) + FT &rarr; new
objects</b>.</li>
<li><b>Analysis</b>: average repeat scans (or sum partial acquisitions),
difference spectra, PCA species count.</li>
<li><b>LCF</b>: pick the <b>Targets (samples, multi-select)</b> and the
<b>References (standards, multi-select)</b>, the component-count range, the
weight bounds and the <b>fit range (eV)</b>; tick <b>Constrain weights to
sum to 1</b> and <b>Align references to target e0 before fitting</b>; then
<b>Run batch LCF</b>. <b>Generate report&hellip;</b> writes a PDF or
Markdown report with page images.</li>
<li><b>Tools</b>: set the element and edge of the selected spectra, and
optionally E0 from the tabulated edge energy (xraydb).</li>
<li><b>Export</b>: <b>Export selected as Athena column (.dat)</b> or
<b>Export ALL mu/norm/flat as Athena project (.prj)</b>.</li>
<li><b>Sample mass</b>: see below.</li>
</ol>
<h2>Reading the result</h2>
<ul>
<li>LCF tries every combination of references within the component-count
range and ranks them (<b>Rank by</b> r2, rms or reduced chi-square). The
coefficients are the fractions of each reference; how close the runner-up
combinations come is a measure of how unique the answer is.</li>
<li>PCA gives the number of independent species in a set of spectra, a
check on how many references an LCF needs.</li>
</ul>
<h2>Common problems</h2>
<ul>
<li>"Larch is required for this step": the installed app (Windows installer,
macOS app) does not include Larch; use a Python install.</li>
<li>Smooth only to find E0 (<b>Smooth for E0/derivative only</b>), never the
data you quantify.</li>
<li>A reference takes a large, chemically implausible weight in LCF, with a
sharp residual at the edge or white line: the spectra are misaligned in
energy. Tick <b>Align references to target e0 before fitting</b>, and narrow
the weight bounds where prior knowledge allows.</li>
</ul>
<h2>In depth</h2>
<p><i>Larch parameters.</i> The pre-edge and post-edge ranges are passed to
Larch EXPLICITLY: leaving them to Larch is a silent pitfall that this app
avoids. The kmin / kmax fields set the Fourier-transform window only; leave
<b>bkg kmax</b> blank to use the same value for the background spline, or set
it wider to fit the autobk spline over more of the data than the FT window
trusts (Athena and literature convention; autobk's own default is the full
data range).</p>
<p><i>Sample mass.</i> Paste the oxide composition (mol% or wt%) or a
formula, pick the element, edge and pellet diameter (<b>&#8960; (mm)</b>),
then <b>Compute sample mass</b>: the masses for a total &mu;t = 1 and 2.5
and for an edge step &Delta;&mu;t = 1 (the Hephaestus rules of thumb). The
<b>target &mu;t</b> field is your own target absorption length (thickness in
units of 1/&mu;): change it from the 2.5 default to get the mass for the
thickness actually wanted, shown alongside the two fixed reference values.
If &Delta;&mu;t = 1 needs several times the &mu;t = 2.5 mass, the absorber
is dilute: measure in fluorescence.</p>"""),
    "Thermal": _guide("Thermal module", """
<p>The <b>DTA / Thermal</b> page measures the glass transition (Tg) of a DTA
or DSC scan, integrates peaks, shows what the furnace was programmed to do
beside what it did, and fits kinetics from several heating rates.</p>
<p>The page starts in Easy mode, which shows what a first analysis needs.
Tick <b>Advanced</b> in the top bar (or press Ctrl+Shift+A) to show every
setting. The switch only shows or hides settings: a value set in Advanced
keeps acting in Easy mode, and the Tg box says so.</p>

<h2>What you need</h2>
<ul>
<li>A TA Instruments SDT / DSC text export (<code>.txt</code>). Its header is
read too: the programmed method, the sample name and the column units come
with the data.</li>
<li>Or any table with a temperature (or time) column and a signal column,
imported in the Library (use <b>Custom import&hellip;</b> when the columns are
not recognised).</li>
<li>For kinetics: the same material measured at several heating rates, as
separate files or as the heating ramps of one cyclic run.</li>
</ul>

<h2>The page at a glance</h2>
<ul>
<li>The top bar applies to every tab: <b>Open&hellip;</b> and <b>Reload</b>, the
<b>File</b> list (thermal records imported in the Library), the <b>Scan</b>
list (the whole run or one segment), the <b>&deg;C</b> / <b>K</b> switch,
<b>Advanced</b> and <b>Guide</b>. The line under it says what the selected
scan is, and anything measured about it that deserves a check.</li>
<li>The tabs on the left: <b>Tg</b>, <b>Program</b>, <b>Peaks / area</b>,
<b>Kinetics</b>, <b>Export</b>.</li>
<li>The plot on the right. Right-click it to save the figure, copy the image
or reset the view. The toolbar above it zooms and pans.</li>
</ul>

<h2>Step by step: measure a Tg</h2>
<ol>
<li>Open the file. A single-ramp file is ready at once. A cyclic or
multi-step file opens on the whole run: temperature against time, with every
segment shaded and numbered.</li>
<li>Pick a scan. In the <b>Scan</b> list, choose one heating segment. The Tg,
peak and result-CSV actions are switched off on the whole run and on the
all-heating and all-cooling views: a tangent is defined on one scan in one
direction, and several passes over the same temperatures are not one.</li>
<li>Check the <b>Signal</b>: the column the step is read on (heat flow, DSC,
DTA).</li>
<li>Set the <b>Window</b>. It must hold the whole step and some flat baseline
on each side (at least about 20 points). Type the two temperatures, or press
<b>Select on plot</b> and drag across the step: the window is set from the
drag and Tg is computed at once. Esc cancels.</li>
<li>Press <b>Compute Tg</b>. All three methods are always computed. The
<b>Method</b> choice sets which construction is drawn and which value the
large line shows.</li>
<li>Save it: <b>Export</b> tab, <b>Export result CSV&hellip;</b> and
<b>Save figure PNG&hellip;</b>.</li>
</ol>

<h2>The plot</h2>
<ul>
<li>The plot opens on the whole curve. The Tg window is shaded on it; the
window and the baselines do not stretch the axes, so a window wider than the
curve leaves no empty half.</li>
<li>To zoom in, drag across the region to look at. The plot shows that
region, with the vertical scale fitted to what is in it. Double-click to see
everything again.</li>
<li>Right-click the plot for <b>Zoom on the Tg window</b>,
<b>Show everything (double-click)</b>, <b>Save figure as PNG&hellip;</b> and
<b>Copy image</b>.</li>
<li>The toolbar above the plot gives a free rectangle (the magnifier), a
pan (the cross), and back and forward through the views.</li>
<li>With <b>Show dY</b> (Advanced) the derivative is drawn on its own axis, on
the right. Its scale always follows the region shown.</li>
<li>A zoom changes the picture only: the Tg window, and so the result, stay
as they are, and the region is kept when a Tg is computed. While
<b>Select on plot</b> is pressed, a drag sets the window instead.</li>
<li>The view starts again on the whole curve when another scan, signal or
unit is chosen.</li>
</ul>

<h2>Reading the result</h2>
<ul>
<li><b>Parallel tangent</b> (default): two baselines, one below and one above
the step, made parallel (their mean slope). Tg is where the signal crosses
the line half-way between them.</li>
<li><b>Double tangent</b>: the classic onset, where the low-temperature
baseline meets the tangent at the steepest point of the step.</li>
<li><b>|dY| max</b>: the inflection, the temperature of the largest |dY/dX|.
It is systematically higher than an onset.</li>
</ul>
<p>Report an onset (a tangent method) as Tg unless a convention says
otherwise, and state the method.</p>
<p>The large line ends with "ok" when nothing measured on this scan casts
doubt on the number, and with "check below" when something does. The value is
given in both cases. The lines under it list every method, the baselines
used, and the checks:</p>
<ul>
<li>The methods agree within 5 &deg;C, or disagree. A disagreement usually
means a window too narrow or too wide, or an overlapping event (a relaxation
peak, the onset of crystallisation).</li>
<li>The window lies partly or entirely outside the scan.</li>
<li>The methods collapsed onto one value: usually a window that holds no
step.</li>
<li>Many points shared the same temperature and were averaged: a coarsely
rounded temperature column.</li>
<li>The segment was cut short, missed its setpoint, or the furnace lost the
programmed rate.</li>
</ul>
<p>On a multi-segment file, every number carries its segment (for example
"seg #3 heat, cycle 2"), so a copied line keeps its context.</p>

<h2>Common problems</h2>
<ul>
<li><b>Compute Tg</b> is greyed out: the whole run or an all-heating view is
selected. Pick one segment in the <b>Scan</b> list.</li>
<li>"The window lies entirely outside this curve": the window belongs to
another segment (a cooling tail, for instance). Set it on the scan on
screen.</li>
<li>The three methods disagree: widen the window so both baselines are flat,
or set the baselines by hand (Advanced).</li>
<li>The file opens but is not split into segments: no clock and
furnace-temperature pair was found, and the record is analysed as one
scan.</li>
<li>A file dropped on the page is refused: it is not a thermal-analysis
export this page can read directly. Import it in the Library with
<b>Custom import&hellip;</b>, then pick it in the <b>File</b> list.</li>
</ul>

<h2>In depth</h2>

<h3>Your own baselines (Advanced)</h3>
<p>Automatic baselines are placed from the derivative peak. To set them by
hand, tick <b>Use these baselines</b> and type ranges: <b>Low</b> (below the
step), <b>High</b> (above it) and, for the double tangent only, <b>Slope</b>
(the steep part). Tick <b>point</b> to give one temperature instead of a
range: that baseline is then drawn parallel to the other one, through the
point. Two points and no range cannot define the baselines: the automatic
ranges are used instead, and the result shows the ranges it used.</p>
<p>Also in Advanced: <b>X axis</b>, <b>dY source</b> (the column the derivative
is taken of), <b>Invert Y</b>, <b>Show dY</b>, and <b>Smoothed dY (10-point
mean)</b>, which smooths the derivative only, never the signal.</p>

<h3>Program tab: what was asked, what happened</h3>
<p><b>Programmed method</b> lists every step the instrument recorded in the
file header. <b>Detected segments vs programme</b> lists what the furnace did,
one row per segment, matched to the step it ran. Click a row to select that
segment. <b>Load .mth&hellip;</b> cross-checks a saved TA method file against
the header; the data file stays authoritative, and a method that does not
match is reported, never applied.</p>
<p>Findings are counted on one amber line; click it to read them. They are
measured facts, not errors:</p>
<ul>
<li><i>Absorbed</i>: a programmed hold the furnace never settled into, so it
left no separate segment. It happened; it is not the same as "not
executed".</li>
<li><i>Target gap</i>: how far a ramp ended from its setpoint. A small gap on
heating is ordinary (the setpoint is reached during the hold that follows);
a cooling ramp that stops short never got there.</li>
<li><i>Control lost below</i>: the temperature under which a cooling ramp no
longer followed the programmed rate. Below it the furnace was coasting, and
a nominal 20 &deg;C/min is not what the specimen saw.</li>
<li><i>Partial</i>: acquisition stopped inside the segment.</li>
</ul>
<p><b>Segment detection</b> (Advanced) holds three settings: the rate window
(minutes the rate is estimated over), the minimum hold and the flat span (a
stretch is a hold when some window of at least the minimum hold varies by no
more than the flat span). <b>Re-detect</b> applies them; <b>Reset</b> returns
to the measured defaults. In a file that carries no method, a genuine ramp
slower than about 0.2 &deg;C/min is detected as a hold: load its
<code>.mth</code> if a run that slow matters.</p>

<h3>Peaks / area tab</h3>
<p>Pick the <b>Signal</b>, type the range, then <b>Integrate</b>,
<b>Find max</b> or <b>Find min</b>. The integral is the area between the
signal and zero over the range (trapezoid rule). No baseline is subtracted:
on a sloping signal, remove the baseline first. A signal other than the Tg
signal is drawn on a second axis. Advanced adds <b>Use derivative</b>.</p>

<h3>Kinetics tab: several heating rates</h3>
<ol>
<li>Add one row per heating rate. <b>Add heating scans of this file</b> takes
each heating segment of the cyclic run on screen, with its measured and
programmed rate. <b>Add files&hellip;</b> takes one specimen per rate (the
usual design); each file's rate is read from its own program. Files dropped
on the Kinetics tab are added the same way. Records ticked
in the list are added with <b>Add ticked</b>. <b>Add blank row</b> is for a
value from the literature or another instrument.</li>
<li>Choose the <b>Quantity</b> (Tg by one of the three methods, or a peak
temperature Tp at a maximum or a minimum) and press
<b>Compute all values</b>. One window, one method and one set of baselines
are used for every row, because the comparison between rates is the
measurement. A row that cannot be measured keeps its place and says why;
<b>Retry failed</b> re-measures only those rows. A value typed by hand is
never overwritten.</li>
<li>Pick the <b>Model</b>. On Tg: Lasocka (Tg = A + B&middot;ln q), Moynihan,
and the Kissinger form. On Tp: Kissinger, Flynn-Wall-Ozawa and
Augis-Bennett. Models that do not suit the quantity are greyed out. Absolute
temperature is used wherever a model needs it, whatever the &deg;C / K
display.</li>
</ol>
<p>The fit is always produced. Objections are counted on one line at the top
of the tab (click it to read them) and are written in the figure and in the
exported CSV: too few distinct rates, a
duplicated rate, a short rate span, a non-monotonic trend, mixed thermal
history, mass loss along the series, a cooling-segment rate, a negative
activation energy, the same segment added twice, a temperature column too
coarse to resolve the transition. Read them before quoting a slope.
Successive cycles of one specimen confound heating rate with thermal history,
and a glass that crystallises on its first heat is not the same material
afterwards.</p>
<p>Right-click a row to include, exclude or remove it, to choose which rate
it uses, or to copy rows for a spreadsheet. <b>Save / reload the series</b>
writes the rows and the fits as CSV and the plot as PNG; a reloaded series
keeps its values as measured.</p>

<h3>Export tab</h3>
<ul>
<li><b>This scan</b>: <b>Export result CSV&hellip;</b> writes one row (the three
Tg values, the window, the baselines, the checks);
<b>Save figure PNG&hellip;</b> writes the plot as shown.</li>
<li><b>Every scan of this file</b>: <b>Export all segments&hellip;</b> writes
one row per segment, each measured on its own with the current window and
method. Holds are left out while <b>Skip hold segments</b> is ticked.</li>
<li><b>Many files (batch)</b>: <b>Run batch&hellip;</b> measures many files with
the current settings: one row per file, one row per segment, or only the
segments that match the scan selected now (same kind and a similar measured
rate). Advanced adds one PNG per file.</li>
</ul>

<h3>Units and clocks</h3>
<p>The <b>&deg;C</b> / <b>K</b> switch converts the axis, the window, the
baselines and any computed Tg in place. The Program tables stay in &deg;C and
minutes, the units the instrument wrote the method in. The unit of the clock
is read from its column name, so an export in seconds or hours gives the same
rates as one in minutes; windows and durations are always shown in
minutes.</p>"""),
    "Processing": _guide("Processing module", """
<p>The Processing module has two workspaces for any technique:
<b>Baseline</b>, for background subtraction with a preview, and
<b>Calculations</b>, the toolbox for everything else.</p>
<h2>What you need</h2>
<p>Spectra in the Library. Both workspaces write their results to the
Library as new spectra; the inputs are never changed.</p>
<h2>Step by step: Baseline</h2>
<ol>
<li>Select one spectrum, or several for a batch.</li>
<li>Choose the <b>Method</b>: arPLS (automatic; &lambda; is the stiffness,
1e7 for broad glass bands), ALS, or poly / unispline / rubberband through
regions you choose (<b>Baseline regions</b>, or <b>Add region by
dragging</b>).</li>
<li><b>Preview</b>, then <b>Apply &rarr; new spectrum (_bl)</b>.</li>
</ol>
<p>The settings are remembered per spectrum, so a batch can mix spectra that
need different settings.</p>
<h2>Step by step: Calculations</h2>
<ol>
<li>Select the spectra. Selection ORDER defines A (and the LCF
target).</li>
<li>Choose the <b>Operation</b>, fill in its parameters (<b>Pick on
plot</b> for positions).</li>
<li><b>Preview</b>, then <b>Apply &rarr; Library</b>.</li>
</ol>
<h2>Reading the result</h2>
<ul>
<li>Linear-combination fitting reports each coefficient, R&sup2; and the
percentages.</li>
<li>Clustering shows a PCA scatter coloured by cluster, the mean spectrum of
each cluster and an assignment table.</li>
</ul>
<h2>Common problems</h2>
<ul>
<li>The baseline follows a broad band: raise arPLS &lambda; (1e7 for glass
bands).</li>
<li>poly / unispline / rubberband refuse to run: they need at least one
baseline region.</li>
<li>Subtraction or LCF uses the wrong spectrum as A: deselect, then select
again in the intended order.</li>
</ul>
<h2>In depth</h2>
<p><i>The Calculations toolbox.</i> Arithmetic between spectra; modulated
addition (blend a reference in over a chosen range with a constant, ramp or
Gaussian envelope); normalisations (max, area, min-max, to a value at
x&#8320;); log / exp / power transforms; x calibration (shift and scale, or
a polynomial against reference lines); x-unit conversion (nm /
cm&#8315;&sup1; / Raman shift / eV); subtract a range mean; remove a peak;
SNV; MSC; median of spectra; crop; resample; smoothing (Savitzky-Golay keeps
peak shapes, the median kills spikes); despiking; derivatives; integrals;
linear-combination fitting (non-negative for physical mixtures);
statistics; cluster analysis of spectral series (KMeans or hierarchical over
a common grid, PCA scores, per-cluster means: for multi-point maps, find
which spectra group together before averaging).</p>"""),
    "SAXS/WAXS": _guide("SAXS/WAXS module", """
<p>The SAXS/WAXS workspace takes scattering data from raw 2D frames or 1D
curves to model-free descriptors, physically constrained fits and
publication figures. It has seven tabs: <b>Curves</b>, <b>Reduction</b>,
<b>Analysis</b>, <b>WAXS</b>, <b>Frames</b>, <b>Fit</b> and
<b>Series figures</b>.</p>
<h2>What you need</h2>
<ul>
<li>1D curves: named-column tables (q / I / sigma, plus dQ, a statistical
sigma, smearing flags and text columns, all kept), or plain two- or
three-column files.</li>
<li>Or the raw 2D frames of a beamstopless instrument, with the empty
capillaries measured in the same session.</li>
<li>For absolute particle fits: the contrast &Delta;&rho;, or the phase and
sample compositions and densities to compute it.</li>
</ul>
<h2>Step by step: from 1D curves</h2>
<ol>
<li><b>Curves</b>: <b>Import curve(s)&hellip;</b>.</li>
<li><b>Reduction</b>: subtract the empty capillary. <i>auto</i> matches the
high-q tail, <i>transmission</i> uses the measured T, <i>physics</i>
computes both attenuations from compositions via xraydb, <i>manual</i>
takes your factor. Inspect the corrected curve before analysing it.</li>
<li><b>Analysis</b>: <b>Guinier</b>, <b>Porod</b> or <b>Peak</b> over a
q range (blank = detected automatically).</li>
<li><b>WAXS</b>: <b>Auto-find + fit peaks</b>.</li>
</ol>
<h2>Step by step: from raw 2D frames</h2>
<ol>
<li><b>Frames</b>: <b>Add folder&hellip;</b> for each session folder, then
<b>Scan frames</b>. Every frame gets a role (sample / empty / calibrant,
from regexes), its session, the beam centre refined from the recorded
direct beam, and diagnostics.</li>
<li>Samples are paired with the empty of the same folder, configuration and
capillary. Check the pairs.</li>
<li><b>Reduce all pairs</b>. The reduced curves join the curve list.
<b>Export for SasView&hellip;</b> writes three-column Q / I / dI files.</li>
</ol>
<h2>Step by step: physical fit</h2>
<ol>
<li><b>Fit</b>: select the curves, with their references.</li>
<li>Give each curve its <i>reference</i>
(<b>Reference of the selected curves</b> &rsaquo; <b>Set</b>): the same
material without the minority component (a parent composition, an untreated
state). A regex rule fills many at once (<b>Apply rule</b>; for example
<code>^(.*)_x&#92;d+$</code> &rarr; <code>&#92;1_x0</code>: every member
of a series gets its x = 0 member).</li>
<li>For particles on an absolute scale, set the <i>contrast</i> &Delta;&rho;
(10<sup>10</sup> cm<sup>-2</sup>) in <b>Particle contrast (spheres on an
absolute scale)</b>, typed or computed (<b>Compute&hellip;</b>)
from a phase formula + density against the sample composition + density
(the stoichiometric ceiling of the phase is computed too).</li>
<li>Click <b>Fit selected curves</b>, then <b>Robustness of the retained
models</b>.</li>
<li>Save with <b>Save&hellip;</b> (JSON); export <b>Tables&hellip;</b> and
<b>Curves&hellip;</b>.</li>
<li><b>Series figures</b>: fill the series table (<b>Import CSV&hellip;</b>
or <b>Fill from curves</b>), then build the figures.</li>
</ol>
<h2>Reading the result</h2>
<ul>
<li>Guinier is valid only for qRg &#8818; 1.3: the report prints qRg max;
take it seriously. Rg is also given as a sphere-equivalent diameter.</li>
<li>The generalised Porod slope m reads the surface character: 4 = smooth
interface, 3&ndash;4 rough, &lt; 3 mass fractal.</li>
<li>A pseudo-Bragg peak gives d = 2&pi;/q0 and an apparent correlation length
from its width.</li>
<li>WAXS: the crystallinity index is crystalline area / total area,
comparable only between samples measured identically.</li>
<li>Fit: sizes and spacings are the robust numbers; amplitudes become volume
fractions only with a contrast you trust. Near-degenerate families
(dBIC &lt; 10 between them) are stated as such, not resolved. Every
rejected structure is listed with its reason in the report.</li>
</ul>
<h2>Common problems</h2>
<ul>
<li>A fake low-q peak in reduced frames: capillary-wall lobes on the
horizontal axis. The sector reduction integrates the four diagonal wedges
only, which avoids them; the frame diagnostics flag them.</li>
<li>Header beam centres can be off by several pixels: keep <b>refine the beam
centre from the direct beam</b> ticked.</li>
<li>An opaque sample (loading class "opaque", &mu;t &gt; 6) gives shapes
only, not reliable intensities.</li>
<li>No structure is retained: the gate found no excess over the reference,
or every candidate failed a rule. Read the rejection reasons before forcing
<i>no gate (always offer structures)</i>.</li>
</ul>
<h2>In depth</h2>
<p><i>Frames.</i> Diagnostics cover capillary-wall lobes on the horizontal
axis (the two bars that average into a fake low-q peak), slit streaks and
saturation. <b>Reduce all pairs</b> integrates the four diagonal wedges
only, scales the empty by the footprint transmission, gives every curve a
loading class (measurable &mu;t &lt; 3, marginal 3&ndash;6, opaque &gt; 6:
shapes only, unreliable) and a usable q range, and normalises per mm of
material when the samples table gives &mu; (or a composition + density).</p>
<p><i>Fit: one engine, physically constrained.</i> For every curve:
(1) <i>base</i> = grain power law (exponent 3.7&ndash;4.7: the outer surfaces
of the powder grains, never a structural level) + a flat level, or + an
Ornstein-Zernike term with &xi; &le; 5 &Aring; (sub-nanometre concentration
fluctuations), chosen by BIC; (2) <i>gate</i>: the ratio of the curve to its
reference, each with its high-q term subtracted and normalised at low q,
must exceed 1 beyond its uncertainty over a factor &ge; 2 in q, with a peak
above the largest ratio between the references themselves (the scatter
between references, e.g. grinding batches). A curve used as a reference gets
no structure. A residual run of the base is shown as a diagnostic only: on
clean featureless curves it fires on the curvature of the grain law itself,
so it cannot decide; (3) <i>candidates</i> on both bases: spheres (Schulz,
+ hard-sphere S(q)), Teubner-Strey (spacing d, correlation length &xi;),
Debye (&xi;), a unified level with a tied Porod prefactor, each also with a
second small population; (4) <i>selection</i>: a structure is retained only
if it converged, has no parameter at a bound, beats its base by dBIC &gt;
10, is visible (&ge; 10 % of the model over a factor &ge; 2 in q) and, for
spheres, has its Guinier knee inside the window.</p>
<p><i>Robustness</i> refits the retained models on perturbed data
(statistical sigma only, q &le; 0.2, last point removed, unsmeared) and
flags any parameter that moves by more than max(20 %, 2&sigma;). Results
save and load as JSON; <b>Tables&hellip;</b> writes xlsx + csv (Excel-safe
ASCII) + md; <b>Curves&hellip;</b> writes one fit file per curve.</p>
<p><i>Series figures.</i> A series table you import or edit (sample, panel,
stacking order, label, colour, marker, family, x-value, quantified) drives
the grid of normalised shifted curves with labels at the curve ends
(<b>Grid of curves</b>), the fit-panel figures (data, model, labelled
components, normalised residuals, I or I q<sup>4</sup>; <b>Fit panels
(group)</b>), the trends against your x-value (<b>Trends vs x</b>; open =
not quantified, faded = not robust) and the 2D frame figure
(<b>2D frame figure&hellip;</b>). Export pdf / svg / png at your dpi
(<b>Export figure&hellip;</b>), and the tables as xlsx / csv / md.</p>
<p><i>Headless.</i> <code>scripts/saxs_pipeline.py init / run / fit /
quick</code> with a JSON project file (curves reduced here or elsewhere,
references, contrast, figures, tables) regenerates a whole campaign; see
docs/SAXS_FITTING.md.</p>"""),
    "Figures": _guide("Figures module", """
<p>The Figures workspace builds publication figures from Library spectra:
build the figure ONCE, then export it at the journal's exact size.</p>
<h2>What you need</h2>
<p>Spectra in the Library; for table plots, point fits and ternaries, a CSV
table; for stick overlays, CIF files.</p>
<h2>Step by step: an XY figure</h2>
<ol>
<li><b>XY builder</b>: select spectra under <b>Library spectra</b>, then
<b>Add selected as layer(s)</b>.</li>
<li>Edit each layer in the table: <b>Type</b>, <b>Color</b>,
<b>Offset</b>, <b>Panel</b>, <b>Axis</b> (L or R for a second y axis).</li>
<li>Set the panel grid (<b>Panels rows&times;cols</b>), a <b>Preset</b>
(Publication, Presentation, Poster: publication-grade fonts and ticks), the
axis titles, <b>log x</b> / <b>log y</b> and <b>legend</b>.</li>
<li>Optional: <b>Add CIF(s)&hellip;</b> for reference stick rows under the
data; set <b>&lambda; (&Aring;)</b> to the wavelength of the measurement.</li>
<li><b>Render</b>, then set <b>W&times;H (cm)</b> and <b>dpi</b> (600 for
line art) and <b>Export&hellip;</b> (PNG, SVG, PDF or TIFF).</li>
</ol>
<h2>The other tabs</h2>
<ul>
<li><b>2D / Series</b>: heatmap, filled or line contours, 3D waterfall
(<b>Render series plot</b>).</li>
<li><b>Table plots</b>: histogram, box, violin, correlation matrix, scatter
from <b>Load table (CSV)&hellip;</b>.</li>
<li><b>Point fitting</b>: a model library with &plusmn;1&sigma; and R&sup2;:
fit Tg against composition, Arrhenius plots, sigmoids.</li>
<li><b>Ternary</b>: composition tables from CSV, with a colour-mapped
property (<b>Render ternary</b>).</li>
<li><b>Raman &harr; XRD</b>: the two-panel identification figure with the
accepted phases annotated (<b>Render identification figure</b>).</li>
</ul>
<h2>Common problems</h2>
<ul>
<li>CIF bars do not line up with the peaks: the <b>&lambda; (&Aring;)</b> of
the overlay differs from the measurement's.</li>
<li>Text too small in print: export at the final size in cm rather than
scaling the image afterwards.</li>
</ul>"""),
    "Fitting": _guide("Fitting module", """
<p>The Fitting module has two workspaces: <b>Peak Fitting</b> for one
spectrum, <b>Multi-Fit</b> for batches. The same JSON models serve both:
refine interactively, then apply to a series.</p>
<h2>What you need</h2>
<p>Baseline-subtracted spectra in the Library.</p>
<h2>Step by step</h2>
<ol>
<li>Peak Fitting: choose the spectrum, add components (<b>Pick peaks on
plot</b>, <b>Auto-find peaks</b> or the <b>Fit param.</b> table), choose the
shapes, then <b>Fit !</b>.</li>
<li>Check the residual and the report; refine bounds, links
(<b>FWHM=#</b>) and fixed parameters (<b>Vary</b>).</li>
<li><b>Save as model&hellip;</b>.</li>
<li>Multi-Fit: select the spectra, choose the model as <b>Recipe</b>,
<b>Run batch fit</b>, <b>Export results to CSV&hellip;</b>.</li>
</ol>
<h2>Reading the result</h2>
<ul>
<li>Widths are HWHM everywhere (historical convention): double them for a
true FWHM.</li>
<li>Use confidence intervals (<b>Conf. intervals</b>, F-test) when a
parameter matters for the conclusion, not just the covariance
&plusmn;1&sigma;.</li>
</ul>
<h2>Common problems</h2>
<ul>
<li>R&sup2; &gt; 0.99 with absurd widths: overlapping components; link the
widths or fix &eta;.</li>
<li>A weak peak is not proposed by auto-find: lower the <b>detection limit
(&times;&sigma;)</b>, or click it with <b>Pick peaks on plot</b>.</li>
</ul>
<h2>In depth</h2>
<p>In Origin-like mode each iteration is one damped Levenberg-Marquardt
update: watch the parameters walk, and stop when &chi;&sup2; stalls (or let
<b>Fit until converged</b> stop when the relative &chi;&sup2; change drops
below <b>&Delta;&chi;&sup2; tol:</b>).</p>"""),
}
