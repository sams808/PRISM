<!-- Generated from qt_help.py by make_user_guide.py. Edit qt_help.py, then regenerate. -->

# PRISM quick-start guide

PRISM imports, processes and analyses spectra and patterns: Raman, XRD,
XAS, thermal analysis (DTA / DSC / TGA), SAXS/WAXS and glass compositions.
Data come in once, through the Library, and every technique workspace works
on them.

*How to read this guide.* Text in **bold** is a label exactly as
it appears on screen. **File › Save project as…** means: open
the **File** menu, then choose **Save project as…**. Each
technique also has a longer guide under **Help › Module guides**.

## Getting started

### 1. Install PRISM

- *Windows:* download `PRISM-<version>-windows-x64-setup.exe`
from the latest release
([github.com/sams808/PRISM/releases/latest](https://github.com/sams808/PRISM/releases/latest))
and run it. No administrator rights are needed. Windows SmartScreen may warn
because the installer is not code-signed: click *More info*, then
*Run anyway*.

- *macOS 14 or later* (Apple silicon and Intel): open Terminal and
run  
`curl -fsSL https://raw.githubusercontent.com/sams808/PRISM/main/packaging/install_mac.sh | bash`  
The same line updates an existing installation.

- *From source* (Python 3.11, any system): see the README on GitHub.
Only this route includes Larch (XAS normalisation and EXAFS) and glasspy
(GlassNet predictions).

### 2. Switch on your modules

A fresh install shows only **Home** and **Library** in the left
rail: every technique module starts switched off.

1. On the Home page, click **Choose modules…** (or use
**Settings › Modules…**).

2. Tick **Enabled** on the card of each technique used on this computer,
or click a preset: **Raman station** (Raman, Fitting, Processing and
Figures), **All modules** or **None**.

3. Close the dialog. The workspaces of the enabled modules appear in the
left rail. The choice is remembered for this user.

### 3. Import data

1. Click **Import files…** (Home page or Library; `Ctrl+O`),
or drop files anywhere on the window.

2. PRISM recognises the format and adds one entry per spectrum to the
**Library**.

3. If a file is not recognised, or the wrong columns are read, use
**Custom import…** (`Ctrl+I`): choose the **Parser**,
the **X column** and the **Y column**, check the preview, then click
**Import**.

4. To import a table copied from Excel, Origin or a text editor, use
**File › Paste data from clipboard** (`Ctrl+Shift+V`).

### 4. Open a workspace

Click a workspace in the left rail, for example **Raman** or
**XRD ID**. The workspace lists the Library spectra. Every derived
spectrum (baseline-subtracted, smoothed, combined, fitted…) is written
back to the Library as a new entry; the original is never changed.
**Undo** (`Ctrl+Z`) steps back through Library changes.
The XAS, HT-XRD and SAXS/WAXS workspaces also have their own import
buttons.

### 5. Save the session

**File › Save project as…** (`Ctrl+S`) writes
one `.prism` file. It holds the Library (with the data arrays
themselves, derived spectra and accepted identifications), the Peak Fitting
parameters, the XAS objects and the HT-XRD series, so the project still
opens when the original files have moved. **File › Open
project…** (`Ctrl+Shift+O`) reopens it. Older project
files still load.

## Home

*What it is for.* The start page: quick actions, one card per enabled
module, and the reference databases installed on this computer.

- The buttons at the top are **Import files…**,
**Open project…**, **Quick-start guide** and
**Settings…**.

- Each enabled module has a card with one button per workspace. With no
module enabled, the page shows **Choose modules…** instead.

- **Reference databases…** lists what is installed: RRUFF, AMCSD,
registered XRD card databases, CIF folders and your Raman reference
library.

*Moving databases to another computer* (for example the
spectrometer's PC). In **Settings › Reference databases…**,
**Export databases…** packs the installed databases into one
folder. On the other computer, **Import a database pack…**
installs that folder where PRISM expects it. Share a pack only with people
who hold the same rights to every database in it.

## Library

*What it is for.* Bringing data in, checking them, combining them,
and sending derived spectra out as text.

*Formats recognised automatically:*

- plain XY text and CSV tables; JCAMP-DX;

- TA SDT thermal exports;

- SAXS EDF (ASCII);

- Rigaku `.rasx`;

- Thermo OMNIC files (DXR Raman microscope): `.spa` spectra with
their stage position, S/N and exposure; `.mapx` maps as one mean
spectrum per region plus, for maps of up to 2000 spectra, one spectrum per
pixel with its stage position in micrometres. OMNIC `.txt` and
`.csv` exports load as plain tables.

*Steps.*

1. Import files (see Getting started). Click a row to preview it.

2. Right-click rows for **Rename…**, **Duplicate**,
**Move up** / **Move down**, **Combine / scale…**, export as
text, or delete.

3. **Combine / scale selected…**: with several spectra selected,
**Sum**, **Average** or **Subtract (1st − rest)**, with
optional weights; with one spectrum selected, scale it by a **Factor**
and an **Offset**. The result is a new spectrum.

4. **File › Export selected as text…** (`Ctrl+E`)
writes two-column text files for Origin, Excel or a notebook.

*Undo.* **Undo** (`Ctrl+Z`) steps back through Library
changes: deletes, renames, duplicates, combine results, applied baselines and
accepted identifications.

## Raman (workbench)

*What it is for.* Everything done to a set of Raman spectra:
compare, clean, correct, measure and export. The ribbon on top has eight
tabs: Spectra, Display, Process, Transform, Analyze, Identify, Sequence and
Export.

*What you need.* Spectra in the Library, in any recognised format.
Set the laser wavelength of each spectrum (right-click ›
**Properties…**) when converting units or searching databases.

*The spectra list.* The tick shows a spectrum on the plot. The
highlight makes it the target of an operation (Ctrl- or Shift-click for
several). Clicking a spectrum always shows it. **Show all**,
**Hide all** and **Only selected** change the ticks; the filter box
above the list hides entries by name (useful for the pixels of a map).

*A typical session.*

1. **Spectra** tab: **Files…** or **Folder…** imports
spectra (the Library import works too).

2. **Display** tab: choose **Overlay**, **Stacked** (spacing set by
**Shift**) or **Panels**.

3. **Process** tab: click an operation, for example
**Advanced baseline**. A panel opens under the ribbon.

4. Set the parameters. **Pick…** fills a field from clicks on the
plot: one click per value, two per range, as many ranges or points as
needed. Right-click, Esc or **Done** ends the picking; the picked ranges
and points are shaded on the plot.

5. **Preview** draws the result dashed. Nothing is changed yet.

6. **Apply** writes the result to the Library as new spectra (undo:
`Ctrl+Z`). **Treat all shown spectra** applies it to every
ticked spectrum; **Hide originals** unticks the inputs afterwards.

7. **Export** tab: save the data or the plot.

*What each tab holds.*

- **Spectra**: import files, a folder or the clipboard (**Paste**);
**Rename…**, **Duplicate**, **Properties…** (colour,
line style and width, display offset and scale, legend text, laser
wavelength, notes), **Remove**, **Remove all**; **Sort** by name,
laser wavelength, acquisition time or maximum; **Colour by property**
(maximum, area, centre of gravity, laser λ…).

- **Display**: layout (**Overlay**, **Stacked**, **Panels**,
**Difference** of two spectra); colour scheme, line width, lines or
points, legend position; display-only **Normalize** and smoothing;
**Log y**, **Grid**, **Zero line**; **Show x as** another unit
(nm, cm⁻¹, Raman shift, eV; Raman shift needs the laser
λ); **Flip x**; **Peak labels** above a threshold;
**Found peaks**; **Cursor** readout of every shown spectrum;
**Annotate** by clicking. **Plot settings…** opens a panel for
titles, limits, font size, the unit of the measured x axis
(**Data x unit**) and the peak-label options (x / y / both, digits,
angle).

- **Process**: **Simple baseline** (mean of a signal-free range),
**Linear baseline** (through one or two ranges), **Advanced baseline**
(arPLS, ALS, polynomial, spline, rubberband, or through anchor points
clicked on the plot; it can also output the baseline itself);
**Normalize** (peak, area, min–max, value at x, peak in a range);
**Smooth** (Savitzky-Golay, moving or triangular average, median,
percentile filter); **Remove spikes**; **Remove a peak**;
**Cut off**; **Offset / stretch**; **SNV**; **Detrend**;
**MSC against a reference**.

- **Transform**: **Arithmetic with a reference**;
**Scaled subtraction** (A − k·B with a live slider);
**Sensitivity correction**; **Average / median**; **Merge**;
**Convert x axis** (wavelength, Raman shift, wavenumber, eV; optional cut
below a value); **Derivative** (orders 1 to 4);
**Interpolate / resample**; **Calibrate x axis** against reference
lines.

- **Analyze**: **Peaks & FWHM** (detected automatically, or
pointed at by hand and added to the detected peaks or replacing them); the
**Peak table…** window; **Integrate** (zero or linear baseline,
centre of gravity); **Extract data** (one row per spectrum);
**Statistics**; shortcuts to Peak Fitting and to mixture analysis in
Calculations. Tables land in **Results** under the plot
(**Copy**, **Save CSV…**).

- **Identify**: **Search in Raman ID**;
**Add selected to my library…**; a quick similarity ranking against
your own library (**Rank my library**); CIF structure overlays
(**Import CIF…**, **CIF manager…**).

- **Sequence**: in any operation panel, **Add to sequence** records
the operation and its parameters as a step. **Show steps** lists the
steps (double-click one to reopen it). Run the sequence
**On highlighted spectra**, **On all shown** or
**On a folder…**; **Save…** and **Load…**
keep it as a JSON file.

- **Export**: **Text files…**, **Combined CSV…**,
**JCAMP-DX…**, **Copy data**; **Export plot…** as PNG,
SVG, PDF, EPS or TIFF at a chosen dpi, **Copy plot**,
**Print…**; the results table as CSV.

*Watch out.*

- The display options (**Normalize**, smoothing, **Show x as**)
change the drawing only. To change the data, use an operation from
Process or Transform.

- Broad glass bands need a stiff baseline: in **Advanced baseline**,
set λ to about 1e7 (see Baseline).

## Raman ID (RRUFF)

*What it is for.* Identifying the minerals in a Raman spectrum,
against the RRUFF database and against your own reference library.

*What you need.* A spectrum in the Library and the RRUFF database on
this computer. The first time, click **Download RRUFF database…**:
it downloads from rruff.net and builds the index in the background, no
Python needed, and is safe to re-run if interrupted.
**Download AMCSD structures…** is needed only to overlay predicted
XRD patterns.

1. Choose the query spectrum at the top.

2. Choose **Match by**: **Peak positions**, or whole-spectrum
similarity (**Spectrum similarity (Pearson)** or
**Spectrum similarity (Euclidean)**).

3. For peak positions: click **Auto-find peaks from spectrum**, then edit
the list by hand if needed (add a weak band, delete a spike). Set the
**Tolerance (cm⁻¹)**.

4. For similarity: choose what to **Compare** (raw spectra, smoothed,
1st or 2nd derivative; derivatives remove a fluorescence slope), an optional
**x range**, and the **Sources**: **RRUFF**, **My library** or
both.

5. Narrow the candidates with the database filters: **Laser λ**
(matched within ±2 nm, so 532 also covers 532.6),
**Orientation**, **Scan** (high-resolution or broad survey) and
**Quality**.

6. Click **Find matches**. Click a hit to overlay it; Shift- or
Ctrl-click to overlay several.

7. Judge the overlay. When a phase is convincing, click
**Accept selected candidate as identification**.

8. Mixtures: after an Accept, the peaks the accepted phase explains leave
the query, and the table shows matches for the remaining peaks (accepted
references are excluded). Repeat until every peak is explained. Each Accept
is undone with `Ctrl+Z`.

*Reading the result.*

- Peak positions: **Match %** is the share of the query's peak intensity
that the reference explains. **Score** is the geometric mean of that
share and of the share of the reference's own peaks (re-detected from its
data file) found in the query. 1 is perfect. The status line calls a best
score of 0.6 or more convincing, 0.4 to 0.6 possible (judge the overlay),
and below 0.4 nothing in the database really fits.

- Similarity: a score of 1 means an identical shape. Hits from your library
are marked "my library".

- Every hit shows the mineral's ideal formula and the reference's laser
wavelength. Double-click a hit (or click **Card / RRUFF page…**)
for its card: composition, measured chemistry, locality, source, laser, data
file, and a button to its page on rruff.info.

- **Show the query peaks** and **Show the candidates' peaks** switch
the peak marks on the plot.

- **Overlay its XRD pattern (CIF) in Raman** sends the matched mineral's
predicted XRD lines (AMCSD structure) to the Raman workspace.

*Your own reference library.* **Add query to my library…**
stores a spectrum you measured (name, laser λ, source, notes).
**Manage library…** renames, removes, exports and imports entries.
The library travels with a database pack (Home).

*Watch out.*

- Relative intensities change with the laser wavelength: filter by your
wavelength and judge the overlay, not only the score.

- RRUFF is a mineral database. A synthetic phase has no entry to find, only
analogues.

- Nothing is labelled until you click Accept. **Clear** starts over on
this spectrum; accepted identifications stay recorded (`Ctrl+Z`
in the Library removes them).

## Peak Fitting

*What it is for.* Decomposing one spectrum into peaks (components)
and reporting their positions, widths and areas with uncertainties.

*What you need.* One spectrum in the Library, baseline-subtracted
first (Baseline, or Raman › Process).

1. Choose the spectrum in **Select from imported**.

2. Add components, in any of three ways: toggle **Pick peaks on plot**
and click each peak apex; or open **Fit param.** and click
**Auto-find peaks**; or type them in the **Fit param.** table
(**+ Component**, **- Component**).

3. In the table, choose each component's **Shape**: G (Gaussian),
GL (pseudo-Voigt), V (true Voigt) or EMG (asymmetric, signed skew). Each
parameter has min / val / max bounds and a **Vary** box.

4. Click **Fit !**.

5. Read **Chi²**, **R²** and the residual, then open
**Quick report**.

*Useful table columns.* **FWHM=#** links a component's width to
another component's. **Name** labels a component (for example
"ν1 PO4"); names follow into the legend, reports and CSV exports. In
**Auto-find peaks**, the **detection limit (×σ)** sets how
strong a candidate must be, in units of the noise: lower it to catch weak
peaks.

*Reading the result.* **Quick report** and
**Report as…** give R², each parameter with its ±1σ
error, and the peak centroids. **Conf. intervals** runs rigorous F-test
profiling. **Export components…** writes the components as CSV;
**Export plot** saves the figure. **Reset params to snapshot** returns
to the values before the last fit.

*Models.* **Save as model…** (in **Fit param.**) stores
the components; **Load model…** reads them back. Models are also
the recipes that **Multi-Fit** applies to many spectra at once. The
installed application keeps them in the `.prism/param_models`
folder of the user's home folder, where an update leaves them alone.

*Classic or Origin-like.* **Classic** runs one complete
Levenberg-Marquardt fit. **Origin-like** is a faithful stepwise
Levenberg-Marquardt, the same behaviour as Origin's NLFit dialog: each
**Iterate:** button (1×, 2×, 5×, 10×) performs
that many damped parameter updates, so the curve can be watched as it moves;
**Step size:** applies only a fraction of each update;
**Fit until converged** repeats until the relative χ² change
drops below the tolerance (**Δχ² tol:**).

*Width convention (important).* The "FWHM" fields are
*half*-widths (HWHM): a historical convention, kept so that old saved
models stay valid. Double them when quoting a true FWHM.

## Multi-Fit

*What it is for.* Fitting the same peak model to many spectra at
once: a series, a map, a temperature run.

*What you need.* A model saved in Peak Fitting (here called a
recipe), or one created here.

1. Select the spectra under **Select spectra to batch-fit**.

2. Choose the **Recipe**. **New…** creates one,
**Edit…** changes it, **Refresh** re-reads the saved
recipes.

3. Optional: tick **Normalize**, and set a **Fit X range**.

4. Keep **Write results into per-spectrum fit params** ticked to find
each spectrum's own result when it is opened in Peak Fitting.

5. Click **Run batch fit**.

*Reading the result.* The table has one row per fitted component.
Click a row to preview that spectrum's fit. **Export results to
CSV…** saves the table. Widths are HWHM, as in Peak Fitting.

## Baseline

*What it is for.* Subtracting a background from one spectrum or from
many at once, with a preview.

1. Select one spectrum, or several for a batch, in the list.

2. Choose the **Method**. arPLS is automatic and is the default; ALS is
similar. poly, unispline and rubberband are fitted through regions you
choose.

3. For poly, unispline and rubberband, give the **Baseline regions**:
type ranges such as `100-400; 1800-2600`, or toggle
**Add region by dragging** and sweep them on the plot. **Clear**
removes them all.

4. **Preview** draws the raw spectrum, the baseline and the subtracted
result. Nothing is changed yet.

5. **Apply → new spectrum (_bl)** writes the subtracted spectra to
the Library with a `_bl` suffix (undo: `Ctrl+Z`).

The settings are remembered per spectrum.

*Tip for glasses.* Broad bands need a stiff arPLS: use λ
around `1e7`. At the usual 1e5 the baseline eats the band
itself. (Verified against the ISG pressure series: λ = 1e7 beat a
hand-drawn baseline.)

## XRD ID

*What it is for.* Phase identification of a powder pattern by
QualX-style search-match, against card databases you register yourself.

*What you need.* A pattern in the Library, and at least one
database. PRISM ships none: register any QualX-format `.sq` file
you have the rights to use, or a folder of your own CIFs.

*Register databases (once).*

- **Add database…** registers one `.sq`;
**Add folder…** registers several at once. A QualX-format file is
indexed once locally (minutes for hundreds of thousands of cards, then
instant). A PRISM-format `.sq`, for example one shared by a
colleague, is used in place.

- **Add CIF folder…** turns a folder of CIFs into a database:
each structure's powder pattern (positions and intensities, so a centred
lattice contributes none of the reflections it extinguishes) is calculated
once and indexed like a card.

- The ticks in **Databases (check = probe)** choose which databases a
search probes. Every hit says which database, source and card code it came
from.

*Search-match.*

1. Choose the **Query pattern**.

2. Click **Auto-find peaks** (or **Pick peaks on plot**, or type the
2θ positions in the peak list).

3. Check **λ (Å)** (default Cu Kα1, 1.5406 Å),
the match tolerance **tol (°2θ)** and **shift ±**.

4. Optional but powerful: the **Chemistry filter**
(**contains all:** elements known to be present; **excludes:**
elements that cannot be) and the **Card filters** (crystal system, card
quality, space group).

5. Click **Search match**. Candidates are ranked by figure of merit and
drawn as stick patterns under the query (Shift- or Ctrl-click to compare
several).

6. Click **Accept selected phase** for a convincing candidate. Its peaks
leave the query and the rest is searched again. Repeat for mixtures;
`Ctrl+Z` undoes.

*Reading the result.*

- **FoM %** is intensity-weighted coverage both ways, weighted by how
closely each line lands. A phase whose strong lines are missing from the
pattern is penalised even if every query peak matches it.

- **Δ2θ** is the offset the card used, within
**shift ±**. When the whole list wants the same large shift, the
diffractometer (zero or displacement error) is the cause, not the
phases.

- A ⚠ in **Matched** means the card's strongest in-range line is
not among the query peaks.

- The **Accepted phases** tab is the ledger: **Remove selected
phase** withdraws one (its peaks return to the search), and
**Export CIFs for Rietveld…** collects the structures for a
refinement.

- **Check Raman-identified phases here** overlays the XRD lines of every
phase accepted in Raman ID. The **Card browser** tab looks up any card by
name, mineral or formula.

*Peak finding.* **Auto-find peaks** removes the background first
and reads its detection limit (**limit ×σ**) in σ of the
LOCAL noise. Counting noise scales as √counts, so it is several times
larger on an amorphous halo than at high angle; a single global threshold
turns that halo into dozens of false reflections. The default is 4σ
(measured: 3σ left about 9 spurious peaks per pattern, 4σ left
1.4, for 0.1% of the real ones). **Peak search options…**
exposes the rest (noise window, background width, smoothing, minimum peak
separation, the Kα2 test, a 2θ search range, an edge margin, the
peak cap), applied live and remembered between sessions.
**show threshold** draws the background and the detection limit, so a
found or missed peak can be explained by looking.

*Database rights.* Respect the licence of every database you
register. Share a converted file only with people covered by the same
rights.

## HT-XRD

*What it is for.* Following a temperature series of XRD patterns:
waterfall, maps, and tracking of each reflection across the series.

*What you need.* A folder of patterns. Temperatures are read from
`.rasx` metadata or, for files without temperature metadata, from
a Jana-style filename template such as `scan_???.xy`.

1. If the files carry no temperature, fill in the **Filename template**
first (otherwise the series is ordered by index, and the status line
warns).

2. Click **Import folder…** (or **Import files…**).

3. **Waterfall** tab: the patterns coloured by temperature
(**Waterfall shift ×**, **Normalize**).

4. **Maps** tab: a heatmap (linear, log, sqrt or power colour scale), a
difference map or difference waterfall against a reference pattern
(**Diff. reference**: "first", an index or a temperature), or a 3D
surface; a time axis from the **Heating rate (°C/min)**; dashed peak
guides (**Guides**: `{slice:2θ; slice:2θ}`
anchors, interpolated).

5. Track the peaks (see below). Results appear in the **Peak tracking**
tab; **Export tracking results to CSV…** saves them.

*Three ways to track a peak.*

1. **Pick track guide** on the waterfall: click the same peak at two or
more temperatures (bottom and top, say), then **Track picked guide**
follows it along that line within **± window (°2θ)**.
One click at an intermediate temperature also works, for a peak that
appears or dies.

2. **Auto-track all peaks** finds every peak of the first pattern and
tracks them all; the generated windows appear in the windows field for
editing.

3. Typed windows, for example `28.5-29.5 @ 28.98; 31-32`, then
**Track peaks across series**. The `@` anchor picks WHICH peak
to track when a window holds more than one.

*Reading the result.* In every mode the fit is seeded from the
previous pattern (**Seed from previous**), so it follows a drifting peak
instead of jumping to a stronger neighbour. A peak weaker than the
**Absence σ** noise threshold is reported as absent instead of a
garbage fit. Vanished and appeared peaks are flagged as transition
signatures, alongside fit-quality anomalies.

## XAS

*What it is for.* XANES and EXAFS: from raw scans to normalised
μ(E), χ(k) and its Fourier transform, then averaging,
linear-combination fitting and export to Athena.

*What you need.* EasyXAFS ZIP files (I0 / It channels), CSV files or
an Athena `.prj` project, imported with the workspace's own
buttons **ZIP…**, **CSV…** and **.prj…**.
Normalisation and EXAFS need Larch (see Troubleshooting); importing a
`.prj` does not.

*The tabs follow the workflow, left to right.*

1. **Pre-processing**: smoothing; energy correction from the Bragg angle
(**A: Bragg+Linear**, **B: Bragg only**); scan-drift alignment by tie
points (**C: Feature alignment (click)**: **Pick pair**, then click the
same feature BEFORE and AFTER).

2. **μ(E) Builder**: choose the **I0 selection** and the It spectra,
ln or log10, optional **Deglitch**, then
**Compute μ → new objects**.

3. **Normalization / EXAFS**: choose the **E0 method** and the
pre-edge (pre1, pre2) and post-edge (norm1, norm2) ranges, then
**Normalize selected μ → new objects**; for EXAFS,
**Compute χ(k) + FT → new objects** (rbkg, k range, k-weight,
window).

4. **Analysis**: **Average selected → new object** for repeat
scans, **Sum selected → new object** for partial acquisitions,
**Difference (1st − 2nd selected) → new object**, and
**PCA across selected (species count)**.

5. **LCF**: linear-combination fitting of target spectra against
reference standards, over every combination of references within a
component-count range; **Run batch LCF**, then
**Generate report…**.

6. **Tools**: assign the element and edge to selected spectra
(optionally setting E0 to the tabulated edge energy).

7. **Export**: Athena column file (`.dat`) or Athena project
(`.prj`).

8. **Sample mass**: the Hephaestus calculator, for preparing a pellet
(below).

*Sample mass.* Paste an oxide composition (mol% or wt%) or a
formula, choose the element, edge and pellet diameter, then
**Compute sample mass**: the masses for a total μt = 1 and 2.5 and for
an edge step Δμt = 1 in a pellet of that diameter.

*Watch out.* Smooth only to find E0 (**Smooth for E0/derivative
only**), never the data you quantify. For LCF, tick **Align references to
target e0 before fitting**: an energy misalignment shows up as a sharp
residual at the edge and an unphysical weight on a reference.

## DTA / Thermal

*What it is for.* The glass transition (Tg) of a DTA or DSC scan,
peak areas and peak temperatures, the furnace program of a run, and kinetics
from several heating rates (Lasocka, Kissinger and others).

*What you need.* A thermal-analysis text export. TA Instruments SDT /
DSC `.txt` exports are read with their header, so the programmed
method comes with the data. Any table with a temperature column and a signal
column also works, through the Library.

1. Open the file: **Open…** in the bar at the top of the page, drop
it on the page, or import it in the Library and pick it in the **File**
list.

2. In the **Scan** list, pick one heating ramp. A cyclic or multi-step run
is split into segments (heat, cool, hold), and a Tg is measured on one
segment.

3. On the **Tg** tab, set the **Window** around the step: type the two
temperatures, or press **Select on plot** and drag across the step.

4. Press **Compute Tg**.

5. Save the result from the **Export** tab: one CSV row, the figure as
PNG, every segment of the file, or a batch of files.

*Reading the result.* The large line gives Tg for the selected
method, followed by "ok" or "check below". All three methods (parallel
tangent, double tangent, |dY| max) and every check are listed under it. A
"check" is a reason to look again, not an error: the value is still given.

*The plot.* Drag across a region of the plot to zoom in on it;
double-click to see the whole curve again.

*Watch out.* The two tangent methods give an onset; **|dY| max**
gives the inflection, which is systematically higher. State which one is
quoted. The page starts in Easy mode; tick **Advanced** (top right, or
Ctrl+Shift+A) for the expert settings. The **Guide** button opens the full
Thermal guide beside the work.

## SAXS/WAXS

*What it is for.* Small- and wide-angle scattering: from raw 2D
frames or 1D curves to model-free descriptors, physical fits and
publication figures.

*What you need.* 1D curves (two- or three-column files, or
named-column tables with q, I, sigma and optionally dQ (resolution), a
statistical sigma and flags), or the raw 2D frames of a beamstopless
instrument.

*The tabs.*

1. **Curves**: **Import curve(s)…**;
**Send selected to Library** shares a curve with the other
workspaces.

2. **Reduction**: choose the **Sample** and the **Empty**
capillary, the **Scale mode** (manual, auto, transmission or
physics-based), then **Subtract empty → corrected curve**. Inspect
the corrected curve before analysing it.

3. **Analysis**: choose a **Curve** and a **q range** (blank =
detected automatically), then **Guinier** (Rg), **Porod** (generalised
Porod slope + background) or **Peak** (pseudo-Bragg peak).

4. **WAXS**: **Auto-find + fit peaks** fits pseudo-Voigt peaks and
reports d-spacings and a crystallinity index.

5. **Frames**: reduces the raw 2D frames of a beamstopless instrument:
inventory, refined beam centres, pairing with the empties, sector reduction
with loading classes (**Scan frames**, then **Reduce all pairs**).

6. **Fit**: the physical fitting workflow. The base is a grain power law
+ a high-q term; a model-free gate against a reference curve decides
whether a structure exists; then spheres (absolute, with a contrast),
Teubner-Strey, Debye and unified levels are compared by BIC under explicit
physical rules.

7. **Series figures**: publication figures and tables from a series
table.

*Watch out.* Guinier is valid only for qRg below about 1.3: the
report prints qRg max, and it should be read. The same chain runs without
the interface from one JSON project file
(`scripts/saxs_pipeline.py`); details in the SAXS/WAXS module
guide and in docs/SAXS_FITTING.md.

## Glass

*What it is for.* Properties calculated from a glass
composition.

1. Paste a composition table (header = oxides, one row per sample, optional
name column), or click **Load CSV…**.

2. Choose the **basis**: mol or wt.

3. Click **Optical basicity Λ**: oxygen-weighted Duffy mixing with
the recommended per-oxide values of Rodriguez & McCloy (PNNL-20184,
Table B.1).

4. Or click **GlassNet predict** (optionally filter the properties, e.g.
Tg, density): Tg, viscosity, density, refractive index and about 80 more
(Cassar 2023, trained on SciGlass).

5. **Export results CSV…** saves the table.

*Watch out.* GlassNet values are estimates to validate, not
measurements. Compare them against SciGlass, INTERGLAD or
glassproperties.com. **GlassNet predict** is greyed out when the optional
glasspy package is not installed (see Troubleshooting).

## Calculations

*What it is for.* Every operation on spectra in one place, for any
technique.

1. Select the spectra in the list. *Selection order matters*: the
first-selected spectrum is A (or the LCF target).

2. Choose the **Operation** and fill in its parameters.
**Pick on plot** fills position parameters from clicks.

3. **Preview** shows the inputs faint and the result bold.

4. **Apply → Library** adds the result as a new spectrum
(undo: `Ctrl+Z`).

*Operations available.*

- Between spectra: add, subtract, multiply, divide, average, weighted sum,
median of spectra, MSC against a reference, and *modulated addition*
(A + w(x)·B with a constant, linear-ramp or Gaussian envelope).

- Per spectrum: scale and offset; normalisation (max, area, min-max, a
value at x₀); log, ln, exp, √, power, reciprocal, |y|; x shift and
x scale; crop; resample; smoothing (Savitzky-Golay, moving average, median);
cosmic-ray despiking; Savitzky-Golay derivatives (1st to 4th); cumulative
integral.

- Raman tools: subtract a range mean (offset baseline), remove a peak
(interpolate across it), SNV; x-axis unit conversion between wavelength,
wavenumber, Raman shift (give the laser λ) and photon energy, with an
optional Jacobian; x-axis calibration against reference lines
("measured -> reference" pairs, polynomial order of your choice,
residuals reported).

- Analysis: linear-combination fitting (target ≈ Σ
cᵢ·refᵢ, free or non-negative coefficients, with R²
and percentages), summary statistics, and clustering of a series (KMeans
or hierarchical, with a PCA scatter coloured by cluster, per-cluster mean
spectra and an assignment table).

## Figures

*What it is for.* Publication figures, built once and exported at
the journal's exact size.

- **XY builder**: **Add selected as layer(s)** stacks Library
spectra as layers. Each layer has its own type (line, scatter, line +
symbols, sticks, filled area, bars, steps), colour, vertical offset, panel
and y axis (left or right). Choose the panel grid
(**Panels rows×cols**), a **Preset** (Publication,
Presentation, Poster), log axes, then **Render**. **Export…**
writes PNG, SVG, PDF or TIFF at an exact size (**W×H (cm)**) and
**dpi**.

- *CIF stick overlays* (in the XY builder): **Add CIF(s)…**
adds reference phases from structure files as the row of short bars under
the data that a Rietveld plot uses. Each phase gets its own band, as bars
(intensity-scaled), ticks (equal-height reflection markers) or overlay (over
the data), with editable colour, panel and row height, and optional
**hkl labels** on the strongest reflections. Positions and heights are
calculated from each structure at the **λ (Å)** you set, so
extinct reflections are absent and a bar's height means something.

- **2D / Series**: heatmap, filled or line contours, 3D waterfall.

- **Table plots**: histogram, box, violin, correlation matrix or
scatter from a CSV table.

- **Point fitting**: Origin's classic models (linear, polynomials,
exponential decay and growth, power law, logarithmic, Boltzmann sigmoid,
Gaussian, Lorentzian, Arrhenius) with parameters ±1σ and
R².

- **Ternary**: composition triangles from a CSV table, optionally
coloured by a value column.

- **Raman ↔ XRD**: the cross-technique figure: the Raman spectrum
with its accepted Raman ID phases, above the XRD pattern with each accepted
phase's reference stick pattern.

## Troubleshooting

- *A workspace is missing from the left rail.* Its module is switched
off: **Settings › Modules…** (or
**Settings › Module switches**).

- *A file is not recognised, or the wrong column is plotted.* Use
**Custom import…** (`Ctrl+I`) and choose the parser and
the X / Y columns yourself.

- *XAS normalisation or EXAFS says that Larch is required.* The
installed app (Windows installer, macOS app) does not include Larch
(xraylarch). Run PRISM from a
Python install with `requirements-xas.txt` (see the README). The
same applies to **GlassNet predict** (glasspy).

- *Raman ID says "RRUFF database not loaded yet."* Click
**Download RRUFF database…**, or install a database pack from
another computer (Home).

- *XRD ID finds nothing.* Check that at least one database is
registered and ticked in **Databases (check = probe)**.

- *Peak widths are half the literature values.* The "FWHM" fields of
Peak Fitting and Multi-Fit are HWHM: double them.

- *The Raman shift axis is wrong.* Set the laser wavelength
(**Properties…**) and the unit of the measured data
(**Plot settings…** › **Data x unit**).

- *The first launch is slow.* Windows scans the new files once; later
launches take a few seconds.

- *PRISM does not start (Windows).* In a command prompt in the
installation folder, run `PRISM.exe --distcheck`. It opens every
workspace off-screen and writes `prism_distcheck.log` next to the
exe.

## Glossary

- *Library*: the list of every spectrum in the session. Workspaces
read from it and write derived spectra back to it.

- *Module*: a group of workspaces (Raman, Fitting, XRD, XAS, Thermal,
Processing, Figures, SAXS/WAXS, Glass) switched on or off in
**Settings › Modules…**.

- *arPLS / ALS*: asymmetric least-squares baselines. λ sets
the stiffness: larger λ, smoother baseline.

- *Component*: one peak of a fit model (shape, centre, width,
amplitude).

- *Model / recipe*: a saved set of components (JSON), reused by Peak
Fitting and Multi-Fit.

- *FWHM / HWHM*: full / half width at half maximum. PRISM's fit
fields labelled "FWHM" hold the HWHM.

- *σ (detection limit)*: a peak must exceed this many times the
noise to be found.

- *FoM*: figure of merit of an XRD search-match candidate.

- *Kα2*: the weaker satellite line of a Cu Kα tube, just
above each Kα1 reflection in 2θ.

- *SNV / MSC*: standard normal variate and multiplicative scatter
correction, two scatter corrections.

- *LCF*: linear-combination fitting: a target spectrum as a weighted
sum of reference spectra.

- *PCA*: principal component analysis; in XAS, an estimate of the
number of species in a set of spectra.

- *μt, Δμt*: total absorption and edge step of an XAS
sample (thickness in units of 1/μ).

- *E0*: the absorption-edge energy used to normalise an XAS
spectrum.

- *Rg, qRg*: radius of gyration from a Guinier fit, and the product
that limits its validity (qRg below about 1.3).

- *Porod slope*: the high-q power-law exponent of a SAXS curve.

- *BIC*: Bayesian information criterion, used to compare SAXS models
with different numbers of parameters.

- *Tg*: glass transition temperature.

- *Segment*: one ramp or hold of a thermal program.

- *Optical basicity Λ*: an electron-donor scale of an oxide
glass, computed from its composition.

## Keyboard shortcuts

`Ctrl+O` import files · `Ctrl+I` custom import
· `Ctrl+Shift+V` paste data · `Ctrl+E`
export selected as text · `Ctrl+S` save project ·
`Ctrl+Shift+O` open project · `Ctrl+Z` undo
· `Ctrl+Q` quit · `F1` this guide.
The **View** menu holds **Dark mode** and the
**Python console** (the live app objects are in scope).


---

# Module guides

The same guides open in the app under Help › Module guides.

## Raman module

The Raman module has two workspaces: **Raman**, the workbench where
spectra are plotted, processed, measured and exported, and **Raman ID**,
which identifies minerals against RRUFF and your own reference library.
Peak fitting is in the Fitting module (**Peak Fitting**,
**Multi-Fit**); the **Raman station** preset switches on both
modules, with Processing and Figures.

### What you need

- Spectra in any recognised format: Thermo OMNIC `.spa` and
`.mapx`, plain text or CSV, JCAMP-DX. A file that is not
recognised goes through **Custom import…**.

- The laser wavelength of each spectrum (right-click ›
**Properties…**), for unit conversion and database filters.

- For identification: the RRUFF database, downloaded once with
**Download RRUFF database…** in Raman ID.

### Step by step: from raw spectrum to result

1. Import the spectra (Library, or Raman › **Spectra** ›
**Files…**).

2. Remove cosmic-ray spikes: **Process** › **Remove spikes**.
**Pick…** forces the removal of spikes you click.

3. Subtract the baseline: **Process** › **Advanced baseline**
(or the Baseline workspace). For broad glass bands use arPLS with λ
≈ 1e7: at 1e5 the baseline eats the band. Check with **Preview**
before **Apply**.

4. Normalise if spectra are compared: **Process** ›
**Normalize**.

5. Identify: **Identify** › **Search in Raman ID**. Find the
peaks, filter the database by your laser λ and sample type, then judge
the overlay yourself: the ranking assists, the decision is yours. Accept
phase by phase for mixtures; every Accept is undone with
`Ctrl+Z` and excluded from the next search.

6. Fit: **Analyze** › **Fit peaks (Peak Fitting)**. Choose
components by clicking apexes, by auto-find or in the table. Shapes are
G / GL / V / EMG; widths are HWHM (double them for a true FWHM). Save the
model to reuse it in Multi-Fit.

7. Export: the **Export** tab, or build the figure in Figures.

A processing chain used often can be recorded once: **Add to
sequence** in each operation panel, then run the **Sequence**
**On a folder…** of new files.

### Reading the result

- **Peaks & FWHM** (Analyze) gives position, height, FWHM (at half
prominence) and area of every peak. This width is a full width, measured on
the data; it is not the HWHM of a fitted component.

- Raman ID, peak positions: **Match %** is the share of the query's
peak intensity a reference explains; **Score** combines it with the share
of the reference's own peaks found in the query. 1 is perfect; below about
0.4 nothing in the database fits.

- Raman ID, similarity: 1 means an identical shape.

- Peak Fitting: R², ±1σ errors and centroids in the
report; **Conf. intervals** for rigorous F-test profiling.

### Common problems

- Compare intensities only within one laser wavelength: resonance changes
relative heights between 532 and 785 nm.

- Cosmic-ray spikes bias fits: despike first.

- A fit with R² > 0.99 and absurd widths means overlapping
components: link widths (**FWHM=#**) or fix η (untick its
**Vary**).

- The Raman shift axis is wrong: set the laser wavelength
(**Properties…**) and the unit of the data (**Plot
settings…** › **Data x unit**).

- A map with thousands of pixels fills the list: type part of the name in
the filter box above the list.

- A synthetic phase is never found: RRUFF is a mineral database and holds
only analogues.

### In depth

*Similarity search.* The Pearson correlation (or a normalised
Euclidean distance) of the whole query against each reference on a common
grid, raw, smoothed, or as first or second derivatives (derivatives remove a
fluorescence slope), optionally inside an x range. The sources are RRUFF's
measured spectra (after the database filters) and your own library.

*Peak-position search.* Candidates are scored by an
intensity-weighted, two-sided peak agreement: the share of the query's peak
intensity the reference explains, and the share of the reference's own
peaks (re-detected from its data file) found in the query; the score is the
geometric mean of the two. The laser filter matches within ±2 nm.

*Coming from Spectragryph.* The peak list with FWHM and areas,
automated peak labels, the multi-spectrum cursor, line and point styles,
legend placement, clipboard copy and paste, drag-and-drop import, simple and
advanced baselines, normalisations, smoothing, despiking, peak removal,
cut-off, SNV / MSC, arithmetic and scaled subtraction, averaging and median,
Raman shift ↔ wavelength conversion, x calibration against reference
lines, derivatives to the 4th order, similarity search with hit lists,
mixture analysis (LCF), peak fitting and processing sequences all have an
equivalent here. Not available: Spectragryph's own `.sgd` /
`.spc` file formats, the spectroscope view, concentration from
Lambert-Beer, film thickness and hardware acquisition.

## XRD module

The XRD module has two workspaces. **XRD ID** is a QualX-style
search-match over card databases you register yourself; PRISM ships none.
**HT-XRD** follows a temperature series of patterns.

### What you need

- A powder pattern in the Library (plain XY, Rigaku `.rasx`,
…).

- At least one database: any QualX-format `.sq` you have the
rights to use, or a folder of your own CIFs.

- For HT-XRD: a folder of patterns with temperatures in their metadata or
in their file names.

### Step by step: register databases (once)

1. **Add database…** registers one `.sq`
(**Add folder…** scans a folder). A QualX-format file is indexed
once locally: minutes for hundreds of thousands of cards, then instant. A
PRISM-format `.sq` is used in place.

2. **Add CIF folder…** turns your own structure files into a
database: every `.cif` under the folder (subfolders included) has
its powder pattern calculated from the structure and indexed like a card.
Intensities come from the structure factor, so systematically absent
reflections are absent rather than listed. Re-add the same folder after
dropping new files in it to recalculate it.

3. The ticks in **Databases (check = probe)** choose which databases
each search probes; every hit shows its source and card code. Identical
cards carried by several databases are shown once.

4. Respect each database's licence: share converted files only with people
covered by the same rights under which it was downloaded.

### Step by step: search-match

1. Choose the **Query pattern** and click **Auto-find peaks** (or
type the 2θ peaks). Check **λ (Å)**: the default is
Cu Kα1, 1.5406 Å.

2. Restrict the chemistry: **contains all:** with the elements known to
be present, **excludes:** with those that cannot be. This is the biggest
help to the ranking.

3. Narrow with the **Card filters** when the crystallography is known:
crystal system and card quality are check-lists; the space-group field
matches by substring.

4. Click **Search match**.

5. Click **Accept selected phase** for each convincing phase. The
accepted phase's reference bars stay on the plot (muted colour), the query
peaks it explains turn grey, and the remainder is searched again. Repeat
until everything is explained. **Clear** starts the session over and
withdraws the accepted phases with it; `Ctrl+Z` in the Library
brings them back.

### Reading the result

- **FoM %** is intensity-weighted coverage both ways: a phase whose
strong lines are absent from your pattern is penalised even if every one of
your peaks matches it.

- **Δ2θ**: **shift ±** lets each card slide by up
to that many °2θ before scoring, the zero or displacement error that
shifts every line the same way. The offset each card used is in this column.
A whole result list wanting the same large shift points to the
diffractometer, not to the phases.

- A ⚠ on the **Matched** count means the card's strongest
in-range line is NOT among your peaks: the one disqualifier a healthy FoM
can hide.

### Common problems

- Dozens of "peaks" on an amorphous halo: keep the background subtraction
and the local noise on (the defaults), and keep the limit at 4σ.

- A visible shoulder is not found, or a bump becomes a peak: tick
**show threshold** and look at where the curve crosses the detection
limit.

- Every candidate needs the same large Δ2θ: correct the
sample displacement or zero error of the measurement first.

- No hit at all: check that a database is ticked, and that the chemistry
filter does not exclude the right answer.

### In depth

*Peak finding.* **Auto-find peaks** is specific to XRD, not the
generic curvature finder: the background (amorphous halo, air scatter,
fluorescence) is estimated and removed FIRST, centres are refined below the
step size, and Kα2 satellites are identified from λ and dropped
instead of entering the search as extra reflections. Peak intensities are
background-subtracted too, so the figure of merit is not skewed by whatever
sits under the low-angle peaks.

The detection limit is read in σ of the LOCAL noise. Counting noise
scales as √counts, so it is several times larger on top of an
amorphous halo than out at high angle; measuring it in a sliding window is
what makes "4σ" mean the same thing across the whole scan. With a
single global σ, the noise riding on a halo comes back as dozens of
"reflections". The default limit is 4σ: measured over 110 simulated
patterns built from real structures, 3σ left about 9 spurious peaks
per pattern and 4σ left 1.4, at a cost of 0.1% of the genuine
ones.

**Peak search options…** opens the rest: how the noise is
measured and over what window, the SNIP background width (blank = estimated
from this pattern's own peak widths), the smoothing width and the minimum
separation of two peaks, the Kα2 position tolerance and intensity
bound, a 2θ range to search in, an edge margin, and the cap on how
many peaks are reported. The dialog stays open, so a setting can be changed,
applied (**Apply and re-find**) and judged against the plot; the setup is
remembered between sessions. **show threshold** draws the estimated
background and the detection limit over the pattern: a peak is found when
it clears the upper curve.

*Accepted phases and Rietveld.* The **Accepted phases** tab lists
what has been identified on the selected pattern, and survives a restart or
a reopened project (the card is looked up again from the source and code
stored on the spectrum). **Remove selected phase** withdraws one
identification: it leaves the record and the overlay, and the peaks it
explained go back into the search box. **Export CIFs for
Rietveld…** collects each accepted phase's structure into one
folder with a `phases.csv` index, ready to load as starting
models in GSAS-II, FullProf, TOPAS or Profex. A phase matched against your
own CIF folder exports THAT file. A COD-derived card is fetched by its COD
number (**download missing from COD**; cached, so a repeat export is
offline) or taken from a local mirror (**Local CIF mirror:**). A card
that is only a d–I line list has no atomic coordinates: no CIF exists
for it, and the export says so per phase instead of quietly writing fewer
files than asked for.

*HT-XRD.* Waterfall plus **Maps**: a heatmap with log or sqrt
scaling reveals weak reflections; the difference map against a reference
slice localises transitions. Track a peak by clicking the same reflection at
two temperatures on the waterfall (**Pick track guide**, then
**Track picked guide**). Absence detection (**Absence σ**)
reports where a peak genuinely vanishes instead of fitting noise; the
vanished and appeared flags are the transition candidates.

*Cross-check with Raman.* **Check Raman-identified phases
here** overlays the XRD reference lines of everything accepted in Raman
ID. Agreement between the two techniques is strong evidence; disagreement
usually means an amorphous phase (Raman-visible, XRD-silent) or trace
crystallites (the reverse).

## XAS module

The XAS workspace takes XANES and EXAFS data from raw scans to
normalised μ(E), χ(k) and its Fourier transform, then to averages,
linear-combination fits and Athena files. The tabs follow the workflow from
left to right.

### What you need

- EasyXAFS ZIP files (I0 / It channels), CSV files or an Athena
`.prj` project, imported with **ZIP…**,
**CSV…** or **.prj…**. Importing a `.prj`
needs no Larch.

- For normalisation and EXAFS: Larch (xraylarch). It is not in the
installed app (Windows installer, macOS app); run PRISM from a Python
install with
`requirements-xas.txt`.

### Step by step

1. **Pre-processing**: smoothing, Bragg-angle energy correction
(**A: Bragg+Linear**, **B: Bragg only**), and tie-point alignment for
scan drift (**C: Feature alignment (click)**: **Pick pair**, then
click matching features BEFORE and AFTER).

2. **μ(E) Builder**: μ = ln(I0/It) (or log10). Tick
**Deglitch**: with z ≈ 6 it removes monochromator glitches without
touching the EXAFS oscillations. **Preview μ**, then
**Compute μ → new objects**.

3. **Normalization / EXAFS**: choose the **E0 method** (larch, deriv
or manual), the pre-edge range (pre1, pre2) and the post-edge range (norm1,
norm2), then **Normalize selected μ → new objects**. For EXAFS,
set rbkg (about 1.0), the k range, the k-weight (2 is the usual glass
choice) and the window, then **Compute χ(k) + FT → new
objects**.

4. **Analysis**: average repeat scans (or sum partial acquisitions),
difference spectra, PCA species count.

5. **LCF**: pick the **Targets (samples, multi-select)** and the
**References (standards, multi-select)**, the component-count range, the
weight bounds and the **fit range (eV)**; tick **Constrain weights to
sum to 1** and **Align references to target e0 before fitting**; then
**Run batch LCF**. **Generate report…** writes a PDF or
Markdown report with page images.

6. **Tools**: set the element and edge of the selected spectra, and
optionally E0 from the tabulated edge energy (xraydb).

7. **Export**: **Export selected as Athena column (.dat)** or
**Export ALL mu/norm/flat as Athena project (.prj)**.

8. **Sample mass**: see below.

### Reading the result

- LCF tries every combination of references within the component-count
range and ranks them (**Rank by** r2, rms or reduced chi-square). The
coefficients are the fractions of each reference; how close the runner-up
combinations come is a measure of how unique the answer is.

- PCA gives the number of independent species in a set of spectra, a
check on how many references an LCF needs.

### Common problems

- "Larch is required for this step": the installed app (Windows installer,
macOS app) does not include Larch; use a Python install.

- Smooth only to find E0 (**Smooth for E0/derivative only**), never the
data you quantify.

- A reference takes a large, chemically implausible weight in LCF, with a
sharp residual at the edge or white line: the spectra are misaligned in
energy. Tick **Align references to target e0 before fitting**, and narrow
the weight bounds where prior knowledge allows.

### In depth

*Larch parameters.* The pre-edge and post-edge ranges are passed to
Larch EXPLICITLY: leaving them to Larch is a silent pitfall that this app
avoids. The kmin / kmax fields set the Fourier-transform window only; leave
**bkg kmax** blank to use the same value for the background spline, or set
it wider to fit the autobk spline over more of the data than the FT window
trusts (Athena and literature convention; autobk's own default is the full
data range).

*Sample mass.* Paste the oxide composition (mol% or wt%) or a
formula, pick the element, edge and pellet diameter (**⌀ (mm)**),
then **Compute sample mass**: the masses for a total μt = 1 and 2.5
and for an edge step Δμt = 1 (the Hephaestus rules of thumb). The
**target μt** field is your own target absorption length (thickness in
units of 1/μ): change it from the 2.5 default to get the mass for the
thickness actually wanted, shown alongside the two fixed reference values.
If Δμt = 1 needs several times the μt = 2.5 mass, the absorber
is dilute: measure in fluorescence.

## Thermal module

The **DTA / Thermal** page measures the glass transition (Tg) of a DTA
or DSC scan, integrates peaks, shows what the furnace was programmed to do
beside what it did, and fits kinetics from several heating rates.

The page starts in Easy mode, which shows what a first analysis needs.
Tick **Advanced** in the top bar (or press Ctrl+Shift+A) to show every
setting. The switch only shows or hides settings: a value set in Advanced
keeps acting in Easy mode, and the Tg box says so.

### What you need

- A TA Instruments SDT / DSC text export (`.txt`). Its header is
read too: the programmed method, the sample name and the column units come
with the data.

- Or any table with a temperature (or time) column and a signal column,
imported in the Library (use **Custom import…** when the columns are
not recognised).

- For kinetics: the same material measured at several heating rates, as
separate files or as the heating ramps of one cyclic run.

### The page at a glance

- The top bar applies to every tab: **Open…** and **Reload**, the
**File** list (thermal records imported in the Library), the **Scan**
list (the whole run or one segment), the **°C** / **K** switch,
**Advanced** and **Guide**. The line under it says what the selected
scan is, and anything measured about it that deserves a check.

- The tabs on the left: **Tg**, **Program**, **Peaks / area**,
**Kinetics**, **Export**.

- The plot on the right. Right-click it to save the figure, copy the image
or reset the view. The toolbar above it zooms and pans.

### Step by step: measure a Tg

1. Open the file. A single-ramp file is ready at once. A cyclic or
multi-step file opens on the whole run: temperature against time, with every
segment shaded and numbered.

2. Pick a scan. In the **Scan** list, choose one heating segment. The Tg,
peak and result-CSV actions are switched off on the whole run and on the
all-heating and all-cooling views: a tangent is defined on one scan in one
direction, and several passes over the same temperatures are not one.

3. Check the **Signal**: the column the step is read on (heat flow, DSC,
DTA).

4. Set the **Window**. It must hold the whole step and some flat baseline
on each side (at least about 20 points). Type the two temperatures, or press
**Select on plot** and drag across the step: the window is set from the
drag and Tg is computed at once. Esc cancels.

5. Press **Compute Tg**. All three methods are always computed. The
**Method** choice sets which construction is drawn and which value the
large line shows.

6. Save it: **Export** tab, **Export result CSV…** and
**Save figure PNG…**.

### The plot

- The plot opens on the whole curve. The Tg window is shaded on it; the
window and the baselines do not stretch the axes, so a window wider than the
curve leaves no empty half.

- To zoom in, drag across the region to look at. The plot shows that
region, with the vertical scale fitted to what is in it. Double-click to see
everything again.

- Right-click the plot for **Zoom on the Tg window**,
**Show everything (double-click)**, **Save figure as PNG…** and
**Copy image**.

- The toolbar above the plot gives a free rectangle (the magnifier), a
pan (the cross), and back and forward through the views.

- With **Show dY** (Advanced) the derivative is drawn on its own axis, on
the right. Its scale always follows the region shown.

- A zoom changes the picture only: the Tg window, and so the result, stay
as they are, and the region is kept when a Tg is computed. While
**Select on plot** is pressed, a drag sets the window instead.

- The view starts again on the whole curve when another scan, signal or
unit is chosen.

### Reading the result

- **Parallel tangent** (default): two baselines, one below and one above
the step, made parallel (their mean slope). Tg is where the signal crosses
the line half-way between them.

- **Double tangent**: the classic onset, where the low-temperature
baseline meets the tangent at the steepest point of the step.

- **|dY| max**: the inflection, the temperature of the largest |dY/dX|.
It is systematically higher than an onset.

Report an onset (a tangent method) as Tg unless a convention says
otherwise, and state the method.

The large line ends with "ok" when nothing measured on this scan casts
doubt on the number, and with "check below" when something does. The value is
given in both cases. The lines under it list every method, the baselines
used, and the checks:

- The methods agree within 5 °C, or disagree. A disagreement usually
means a window too narrow or too wide, or an overlapping event (a relaxation
peak, the onset of crystallisation).

- The window lies partly or entirely outside the scan.

- The methods collapsed onto one value: usually a window that holds no
step.

- Many points shared the same temperature and were averaged: a coarsely
rounded temperature column.

- The segment was cut short, missed its setpoint, or the furnace lost the
programmed rate.

On a multi-segment file, every number carries its segment (for example
"seg #3 heat, cycle 2"), so a copied line keeps its context.

### Common problems

- **Compute Tg** is greyed out: the whole run or an all-heating view is
selected. Pick one segment in the **Scan** list.

- "The window lies entirely outside this curve": the window belongs to
another segment (a cooling tail, for instance). Set it on the scan on
screen.

- The three methods disagree: widen the window so both baselines are flat,
or set the baselines by hand (Advanced).

- The file opens but is not split into segments: no clock and
furnace-temperature pair was found, and the record is analysed as one
scan.

- A file dropped on the page is refused: it is not a thermal-analysis
export this page can read directly. Import it in the Library with
**Custom import…**, then pick it in the **File** list.

### In depth

#### Your own baselines (Advanced)

Automatic baselines are placed from the derivative peak. To set them by
hand, tick **Use these baselines** and type ranges: **Low** (below the
step), **High** (above it) and, for the double tangent only, **Slope**
(the steep part). Tick **point** to give one temperature instead of a
range: that baseline is then drawn parallel to the other one, through the
point. Two points and no range cannot define the baselines: the automatic
ranges are used instead, and the result shows the ranges it used.

Also in Advanced: **X axis**, **dY source** (the column the derivative
is taken of), **Invert Y**, **Show dY**, and **Smoothed dY (10-point
mean)**, which smooths the derivative only, never the signal.

#### Program tab: what was asked, what happened

**Programmed method** lists every step the instrument recorded in the
file header. **Detected segments vs programme** lists what the furnace did,
one row per segment, matched to the step it ran. Click a row to select that
segment. **Load .mth…** cross-checks a saved TA method file against
the header; the data file stays authoritative, and a method that does not
match is reported, never applied.

Findings are counted on one amber line; click it to read them. They are
measured facts, not errors:

- *Absorbed*: a programmed hold the furnace never settled into, so it
left no separate segment. It happened; it is not the same as "not
executed".

- *Target gap*: how far a ramp ended from its setpoint. A small gap on
heating is ordinary (the setpoint is reached during the hold that follows);
a cooling ramp that stops short never got there.

- *Control lost below*: the temperature under which a cooling ramp no
longer followed the programmed rate. Below it the furnace was coasting, and
a nominal 20 °C/min is not what the specimen saw.

- *Partial*: acquisition stopped inside the segment.

**Segment detection** (Advanced) holds three settings: the rate window
(minutes the rate is estimated over), the minimum hold and the flat span (a
stretch is a hold when some window of at least the minimum hold varies by no
more than the flat span). **Re-detect** applies them; **Reset** returns
to the measured defaults. In a file that carries no method, a genuine ramp
slower than about 0.2 °C/min is detected as a hold: load its
`.mth` if a run that slow matters.

#### Peaks / area tab

Pick the **Signal**, type the range, then **Integrate**,
**Find max** or **Find min**. The integral is the area between the
signal and zero over the range (trapezoid rule). No baseline is subtracted:
on a sloping signal, remove the baseline first. A signal other than the Tg
signal is drawn on a second axis. Advanced adds **Use derivative**.

#### Kinetics tab: several heating rates

1. Add one row per heating rate. **Add heating scans of this file** takes
each heating segment of the cyclic run on screen, with its measured and
programmed rate. **Add files…** takes one specimen per rate (the
usual design); each file's rate is read from its own program. Files dropped
on the Kinetics tab are added the same way. Records ticked
in the list are added with **Add ticked**. **Add blank row** is for a
value from the literature or another instrument.

2. Choose the **Quantity** (Tg by one of the three methods, or a peak
temperature Tp at a maximum or a minimum) and press
**Compute all values**. One window, one method and one set of baselines
are used for every row, because the comparison between rates is the
measurement. A row that cannot be measured keeps its place and says why;
**Retry failed** re-measures only those rows. A value typed by hand is
never overwritten.

3. Pick the **Model**. On Tg: Lasocka (Tg = A + B·ln q), Moynihan,
and the Kissinger form. On Tp: Kissinger, Flynn-Wall-Ozawa and
Augis-Bennett. Models that do not suit the quantity are greyed out. Absolute
temperature is used wherever a model needs it, whatever the °C / K
display.

The fit is always produced. Objections are counted on one line at the top
of the tab (click it to read them) and are written in the figure and in the
exported CSV: too few distinct rates, a
duplicated rate, a short rate span, a non-monotonic trend, mixed thermal
history, mass loss along the series, a cooling-segment rate, a negative
activation energy, the same segment added twice, a temperature column too
coarse to resolve the transition. Read them before quoting a slope.
Successive cycles of one specimen confound heating rate with thermal history,
and a glass that crystallises on its first heat is not the same material
afterwards.

Right-click a row to include, exclude or remove it, to choose which rate
it uses, or to copy rows for a spreadsheet. **Save / reload the series**
writes the rows and the fits as CSV and the plot as PNG; a reloaded series
keeps its values as measured.

#### Export tab

- **This scan**: **Export result CSV…** writes one row (the three
Tg values, the window, the baselines, the checks);
**Save figure PNG…** writes the plot as shown.

- **Every scan of this file**: **Export all segments…** writes
one row per segment, each measured on its own with the current window and
method. Holds are left out while **Skip hold segments** is ticked.

- **Many files (batch)**: **Run batch…** measures many files with
the current settings: one row per file, one row per segment, or only the
segments that match the scan selected now (same kind and a similar measured
rate). Advanced adds one PNG per file.

#### Units and clocks

The **°C** / **K** switch converts the axis, the window, the
baselines and any computed Tg in place. The Program tables stay in °C and
minutes, the units the instrument wrote the method in. The unit of the clock
is read from its column name, so an export in seconds or hours gives the same
rates as one in minutes; windows and durations are always shown in
minutes.

## Processing module

The Processing module has two workspaces for any technique:
**Baseline**, for background subtraction with a preview, and
**Calculations**, the toolbox for everything else.

### What you need

Spectra in the Library. Both workspaces write their results to the
Library as new spectra; the inputs are never changed.

### Step by step: Baseline

1. Select one spectrum, or several for a batch.

2. Choose the **Method**: arPLS (automatic; λ is the stiffness,
1e7 for broad glass bands), ALS, or poly / unispline / rubberband through
regions you choose (**Baseline regions**, or **Add region by
dragging**).

3. **Preview**, then **Apply → new spectrum (_bl)**.

The settings are remembered per spectrum, so a batch can mix spectra that
need different settings.

### Step by step: Calculations

1. Select the spectra. Selection ORDER defines A (and the LCF
target).

2. Choose the **Operation**, fill in its parameters (**Pick on
plot** for positions).

3. **Preview**, then **Apply → Library**.

### Reading the result

- Linear-combination fitting reports each coefficient, R² and the
percentages.

- Clustering shows a PCA scatter coloured by cluster, the mean spectrum of
each cluster and an assignment table.

### Common problems

- The baseline follows a broad band: raise arPLS λ (1e7 for glass
bands).

- poly / unispline / rubberband refuse to run: they need at least one
baseline region.

- Subtraction or LCF uses the wrong spectrum as A: deselect, then select
again in the intended order.

### In depth

*The Calculations toolbox.* Arithmetic between spectra; modulated
addition (blend a reference in over a chosen range with a constant, ramp or
Gaussian envelope); normalisations (max, area, min-max, to a value at
x₀); log / exp / power transforms; x calibration (shift and scale, or
a polynomial against reference lines); x-unit conversion (nm /
cm⁻¹ / Raman shift / eV); subtract a range mean; remove a peak;
SNV; MSC; median of spectra; crop; resample; smoothing (Savitzky-Golay keeps
peak shapes, the median kills spikes); despiking; derivatives; integrals;
linear-combination fitting (non-negative for physical mixtures);
statistics; cluster analysis of spectral series (KMeans or hierarchical over
a common grid, PCA scores, per-cluster means: for multi-point maps, find
which spectra group together before averaging).

## SAXS/WAXS module

The SAXS/WAXS workspace takes scattering data from raw 2D frames or 1D
curves to model-free descriptors, physically constrained fits and
publication figures. It has seven tabs: **Curves**, **Reduction**,
**Analysis**, **WAXS**, **Frames**, **Fit** and
**Series figures**.

### What you need

- 1D curves: named-column tables (q / I / sigma, plus dQ, a statistical
sigma, smearing flags and text columns, all kept), or plain two- or
three-column files.

- Or the raw 2D frames of a beamstopless instrument, with the empty
capillaries measured in the same session.

- For absolute particle fits: the contrast Δρ, or the phase and
sample compositions and densities to compute it.

### Step by step: from 1D curves

1. **Curves**: **Import curve(s)…**.

2. **Reduction**: subtract the empty capillary. *auto* matches the
high-q tail, *transmission* uses the measured T, *physics*
computes both attenuations from compositions via xraydb, *manual*
takes your factor. Inspect the corrected curve before analysing it.

3. **Analysis**: **Guinier**, **Porod** or **Peak** over a
q range (blank = detected automatically).

4. **WAXS**: **Auto-find + fit peaks**.

### Step by step: from raw 2D frames

1. **Frames**: **Add folder…** for each session folder, then
**Scan frames**. Every frame gets a role (sample / empty / calibrant,
from regexes), its session, the beam centre refined from the recorded
direct beam, and diagnostics.

2. Samples are paired with the empty of the same folder, configuration and
capillary. Check the pairs.

3. **Reduce all pairs**. The reduced curves join the curve list.
**Export for SasView…** writes three-column Q / I / dI files.

### Step by step: physical fit

1. **Fit**: select the curves, with their references.

2. Give each curve its *reference*
(**Reference of the selected curves** › **Set**): the same
material without the minority component (a parent composition, an untreated
state). A regex rule fills many at once (**Apply rule**; for example
`^(.*)_x\d+$` → `\1_x0`: every member
of a series gets its x = 0 member).

3. For particles on an absolute scale, set the *contrast* Δρ
(10^10 cm^-2) in **Particle contrast (spheres on an
absolute scale)**, typed or computed (**Compute…**)
from a phase formula + density against the sample composition + density
(the stoichiometric ceiling of the phase is computed too).

4. Click **Fit selected curves**, then **Robustness of the retained
models**.

5. Save with **Save…** (JSON); export **Tables…** and
**Curves…**.

6. **Series figures**: fill the series table (**Import CSV…**
or **Fill from curves**), then build the figures.

### Reading the result

- Guinier is valid only for qRg ≲ 1.3: the report prints qRg max;
take it seriously. Rg is also given as a sphere-equivalent diameter.

- The generalised Porod slope m reads the surface character: 4 = smooth
interface, 3–4 rough, < 3 mass fractal.

- A pseudo-Bragg peak gives d = 2π/q0 and an apparent correlation length
from its width.

- WAXS: the crystallinity index is crystalline area / total area,
comparable only between samples measured identically.

- Fit: sizes and spacings are the robust numbers; amplitudes become volume
fractions only with a contrast you trust. Near-degenerate families
(dBIC < 10 between them) are stated as such, not resolved. Every
rejected structure is listed with its reason in the report.

### Common problems

- A fake low-q peak in reduced frames: capillary-wall lobes on the
horizontal axis. The sector reduction integrates the four diagonal wedges
only, which avoids them; the frame diagnostics flag them.

- Header beam centres can be off by several pixels: keep **refine the beam
centre from the direct beam** ticked.

- An opaque sample (loading class "opaque", μt > 6) gives shapes
only, not reliable intensities.

- No structure is retained: the gate found no excess over the reference,
or every candidate failed a rule. Read the rejection reasons before forcing
*no gate (always offer structures)*.

### In depth

*Frames.* Diagnostics cover capillary-wall lobes on the horizontal
axis (the two bars that average into a fake low-q peak), slit streaks and
saturation. **Reduce all pairs** integrates the four diagonal wedges
only, scales the empty by the footprint transmission, gives every curve a
loading class (measurable μt < 3, marginal 3–6, opaque > 6:
shapes only, unreliable) and a usable q range, and normalises per mm of
material when the samples table gives μ (or a composition + density).

*Fit: one engine, physically constrained.* For every curve:
(1) *base* = grain power law (exponent 3.7–4.7: the outer surfaces
of the powder grains, never a structural level) + a flat level, or + an
Ornstein-Zernike term with ξ ≤ 5 Å (sub-nanometre concentration
fluctuations), chosen by BIC; (2) *gate*: the ratio of the curve to its
reference, each with its high-q term subtracted and normalised at low q,
must exceed 1 beyond its uncertainty over a factor ≥ 2 in q, with a peak
above the largest ratio between the references themselves (the scatter
between references, e.g. grinding batches). A curve used as a reference gets
no structure. A residual run of the base is shown as a diagnostic only: on
clean featureless curves it fires on the curvature of the grain law itself,
so it cannot decide; (3) *candidates* on both bases: spheres (Schulz,
+ hard-sphere S(q)), Teubner-Strey (spacing d, correlation length ξ),
Debye (ξ), a unified level with a tied Porod prefactor, each also with a
second small population; (4) *selection*: a structure is retained only
if it converged, has no parameter at a bound, beats its base by dBIC >
10, is visible (≥ 10 % of the model over a factor ≥ 2 in q) and, for
spheres, has its Guinier knee inside the window.

*Robustness* refits the retained models on perturbed data
(statistical sigma only, q ≤ 0.2, last point removed, unsmeared) and
flags any parameter that moves by more than max(20 %, 2σ). Results
save and load as JSON; **Tables…** writes xlsx + csv (Excel-safe
ASCII) + md; **Curves…** writes one fit file per curve.

*Series figures.* A series table you import or edit (sample, panel,
stacking order, label, colour, marker, family, x-value, quantified) drives
the grid of normalised shifted curves with labels at the curve ends
(**Grid of curves**), the fit-panel figures (data, model, labelled
components, normalised residuals, I or I q^4; **Fit panels
(group)**), the trends against your x-value (**Trends vs x**; open =
not quantified, faded = not robust) and the 2D frame figure
(**2D frame figure…**). Export pdf / svg / png at your dpi
(**Export figure…**), and the tables as xlsx / csv / md.

*Headless.* `scripts/saxs_pipeline.py init / run / fit /
quick` with a JSON project file (curves reduced here or elsewhere,
references, contrast, figures, tables) regenerates a whole campaign; see
docs/SAXS_FITTING.md.

## Figures module

The Figures workspace builds publication figures from Library spectra:
build the figure ONCE, then export it at the journal's exact size.

### What you need

Spectra in the Library; for table plots, point fits and ternaries, a CSV
table; for stick overlays, CIF files.

### Step by step: an XY figure

1. **XY builder**: select spectra under **Library spectra**, then
**Add selected as layer(s)**.

2. Edit each layer in the table: **Type**, **Color**,
**Offset**, **Panel**, **Axis** (L or R for a second y axis).

3. Set the panel grid (**Panels rows×cols**), a **Preset**
(Publication, Presentation, Poster: publication-grade fonts and ticks), the
axis titles, **log x** / **log y** and **legend**.

4. Optional: **Add CIF(s)…** for reference stick rows under the
data; set **λ (Å)** to the wavelength of the measurement.

5. **Render**, then set **W×H (cm)** and **dpi** (600 for
line art) and **Export…** (PNG, SVG, PDF or TIFF).

### The other tabs

- **2D / Series**: heatmap, filled or line contours, 3D waterfall
(**Render series plot**).

- **Table plots**: histogram, box, violin, correlation matrix, scatter
from **Load table (CSV)…**.

- **Point fitting**: a model library with ±1σ and R²:
fit Tg against composition, Arrhenius plots, sigmoids.

- **Ternary**: composition tables from CSV, with a colour-mapped
property (**Render ternary**).

- **Raman ↔ XRD**: the two-panel identification figure with the
accepted phases annotated (**Render identification figure**).

### Common problems

- CIF bars do not line up with the peaks: the **λ (Å)** of
the overlay differs from the measurement's.

- Text too small in print: export at the final size in cm rather than
scaling the image afterwards.

## Fitting module

The Fitting module has two workspaces: **Peak Fitting** for one
spectrum, **Multi-Fit** for batches. The same JSON models serve both:
refine interactively, then apply to a series.

### What you need

Baseline-subtracted spectra in the Library.

### Step by step

1. Peak Fitting: choose the spectrum, add components (**Pick peaks on
plot**, **Auto-find peaks** or the **Fit param.** table), choose the
shapes, then **Fit !**.

2. Check the residual and the report; refine bounds, links
(**FWHM=#**) and fixed parameters (**Vary**).

3. **Save as model…**.

4. Multi-Fit: select the spectra, choose the model as **Recipe**,
**Run batch fit**, **Export results to CSV…**.

### Reading the result

- Widths are HWHM everywhere (historical convention): double them for a
true FWHM.

- Use confidence intervals (**Conf. intervals**, F-test) when a
parameter matters for the conclusion, not just the covariance
±1σ.

### Common problems

- R² > 0.99 with absurd widths: overlapping components; link the
widths or fix η.

- A weak peak is not proposed by auto-find: lower the **detection limit
(×σ)**, or click it with **Pick peaks on plot**.

### In depth

In Origin-like mode each iteration is one damped Levenberg-Marquardt
update: watch the parameters walk, and stop when χ² stalls (or let
**Fit until converged** stop when the relative χ² change drops
below **Δχ² tol:**).


---

## PRISM 2.10.0

*Platform for Research In Spectroscopy & Materials*

Import, process, and analyze scientific spectra: Raman, XAS/XANES/EXAFS,
DTA/DSC/TGA, XRD (including phase identification and high-temperature
series), SAXS.

Source: `github.com/sams808/PRISM`

### Please cite the reference databases that contribute to your work

**RRUFF** (Raman reference spectra): Lafuente B, Downs R T, Yang H,
Stone N (2015) "The power of databases: the RRUFF project." In: Highlights
in Mineralogical Crystallography, pp 1–30. Also acknowledge each matched
sample's owner/source shown in the Raman ID workspace.

**AMCSD** (crystal structures used for XRD overlays): Downs R T,
Hall-Wallace M (2003) "The American Mineralogist Crystal Structure
Database." American Mineralogist 88, 247–250.

© 2026 NOME Group, Washington State University.
Licensed under the MIT License — see LICENSE.

### Built on

numpy · scipy · pandas · matplotlib · lmfit · rampy · scikit-learn ·
PySide6 · xraylarch (optional, XAS)
