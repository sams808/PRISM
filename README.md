# PRISM — Platform for Research In Spectroscopy & Materials

PRISM is a desktop application that imports, processes and analyses spectra
and patterns: Raman (with mineral identification), XRD (phase identification
and high-temperature series), XAS/XANES/EXAFS, DTA/DSC/TGA thermal analysis,
SAXS/WAXS, glass property prediction, and publication figures. Data come in
once, through the Library, and each technique has its own workspace.

## Install

### Windows

1. Open the [latest release](https://github.com/sams808/PRISM/releases/latest).
2. Download `PRISM-<version>-windows-x64-setup.exe` and run it.
   No administrator rights are needed; PRISM installs for the current user
   with a Start-menu entry and an uninstaller.
3. Windows SmartScreen may warn that the installer is not code-signed:
   click **More info**, then **Run anyway**.

To update, run the newer installer over the old one. Databases, projects and
settings are kept.

### macOS (Apple silicon and Intel, macOS 14 or later)

Open Terminal and run:

```bash
curl -fsSL https://raw.githubusercontent.com/sams808/PRISM/main/packaging/install_mac.sh | bash
```

The script downloads the disk image that matches the Mac from the latest
release, checks it, installs `PRISM.app` in `/Applications` (or
`~/Applications`) and opens it. Run the same line again to update.

The disk images (`PRISM-<version>-macos-arm64.dmg` for Apple silicon,
`PRISM-<version>-macos-x86_64.dmg` for Intel) are also on the release page.
PRISM is not notarised by Apple, so a disk image downloaded with a browser is
blocked at the first launch: click **Done**, then
**System Settings › Privacy & Security › Open Anyway**. This is needed once.

### From source (any system)

Python 3.11 is required.

```bash
git clone https://github.com/sams808/PRISM.git
cd PRISM
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements-qt.txt
python qt_main.py
```

Optional extras, each installed the same way:

| File | Adds | Needed for |
|---|---|---|
| `requirements-xas.txt` | xraylarch | XAS normalisation, EXAFS and Fourier transform |
| `requirements-glass.txt` | glasspy | GlassNet predictions (Glass workspace) |
| `requirements-saxs-edf.txt` | pyFAI, fabio | raw EDF frames (SAXS/WAXS workspace) |
| `requirements-dev.txt` | pytest, pytest-qt | running the tests |

The installed apps (Windows installer, macOS app) do not include xraylarch
or glasspy: the Larch-based XAS steps and GlassNet predictions need the
source install.

On Windows, `scripts\install.bat` does the same on the system `py -3.11`
(no venv) and puts a `PRISM.bat` shortcut on the Desktop;
`scripts\update.bat` later pulls the latest code and refreshes the
dependencies.

## First steps

1. **Switch on your modules.** A fresh install starts with every technique
   module off. On the Home page click **Choose modules…** (or
   **Settings › Modules…**) and tick the techniques used on this computer,
   or pick a preset (**Raman station** = Raman, Fitting, Processing,
   Figures). The choice is remembered per user.
2. **Import data.** **Import files…** (`Ctrl+O`) or drop files on the window.
   Unrecognised files go through **Custom import…** (`Ctrl+I`), where the
   parser and the X/Y columns are chosen by hand.
3. **Open a workspace** in the left rail. Derived spectra (baseline-subtracted,
   combined, fitted…) are written back to the Library as new entries.
4. **Save the session.** **File › Save project as…** (`Ctrl+S`) writes one
   `.prism` file that holds the data themselves, so it still opens when the
   original files have moved.
5. **Read the guide.** `F1` opens the quick-start guide; **Help › Module
   guides** holds one guide per technique. The same text is in
   [docs/USER_GUIDE.md](docs/USER_GUIDE.md).

## Workspaces

| Workspace | What it is for |
|---|---|
| **Home** | Quick actions, one card per enabled module, the reference databases on this computer. |
| **Library** | Import (plain XY/CSV, JCAMP-DX, TA SDT thermal exports, SAXS EDF ASCII, Rigaku `.rasx`, Thermo OMNIC `.spa` and `.mapx`), preview, rename, combine, export as text, undo. |
| **Raman** | The Raman workbench: plot and compare; baselines, normalisation, smoothing, despiking, unit conversion, calibration; peak tables and integration; recorded processing sequences; export of data and plots. |
| **Raman ID** | Mineral identification against RRUFF and your own reference library, by peak positions or whole-spectrum similarity, with database filters and iterative Accept for mixtures. |
| **Peak Fitting** | Gaussian, pseudo-Voigt, Voigt and EMG peak fitting with bounds, links, F-test confidence intervals and saved models; classic or Origin-style stepwise Levenberg-Marquardt. |
| **Multi-Fit** | One saved model fitted to many spectra at once; results table and CSV. |
| **Baseline** | arPLS, ALS, polynomial, spline and rubberband baselines with preview and batch apply. |
| **XRD ID** | QualX-style search-match over card databases you register (PRISM ships none) and your own CIF folders; iterative Accept, Rietveld CIF export, Raman↔XRD cross-check. |
| **HT-XRD** | Temperature series: waterfall, heatmaps and difference maps, peak tracking with absence detection and transition flags. |
| **XAS** | EasyXAFS / CSV / Athena import, μ(E) with deglitching, Larch normalisation and EXAFS, averaging, PCA, combinatorial LCF with reports, sample-mass calculator, Athena export. |
| **DTA / Thermal** | DTA / DSC / TGA: glass transition by three methods, cyclic programs, multi-rate kinetics. |
| **SAXS/WAXS** | 1D curves and raw 2D frames: reduction, Guinier/Porod/peak analysis, WAXS crystallinity, physically constrained fits, series figures, headless pipeline ([docs/SAXS_FITTING.md](docs/SAXS_FITTING.md)). |
| **Glass** | Optical basicity and GlassNet property predictions from composition tables. |
| **Calculations** | The spectrum toolbox: arithmetic, normalisation, transforms, smoothing, derivatives, unit conversion, calibration, linear-combination fitting, statistics, clustering. |
| **Figures** | Publication figures: multi-layer XY plots with CIF stick rows, maps, table plots, point fitting, ternaries, Raman↔XRD figures; export at exact size and dpi. |

## Reference databases

**RRUFF and AMCSD (Raman ID).** In the Raman ID workspace, click
**Download RRUFF database…** (and **Download AMCSD structures…** for XRD
overlays). The download runs in the background, needs no Python, and can be
re-run if interrupted. Without opening the interface:
`Download-RRUFF-database.bat` next to `PRISM.exe` (it runs
`PRISM.exe --build-rruff-cache`; progress in `rruff_download.log`), or, from
source, `python qt_main.py --build-rruff-cache`. The cache lands in
`~/.raman_cache/rruff/` (about 1.2 GB for about 28,000 spectra of about
2,500 minerals). Please cite RRUFF: Lafuente, Downs, Yang & Stone (2015),
"The power of databases: the RRUFF project".

**XRD card databases (XRD ID).** PRISM ships no XRD reference data. Register
any QualX-format `.sq` file you have the rights to use with
**Add database…** (or **Add folder…**), or a folder of your own CIFs with
**Add CIF folder…**. A QualX-format file is converted once into PRISM's
indexed format under `~/.raman_cache/xrd_id/imported/` (minutes for hundreds
of thousands of cards; searches then take about a second). A PRISM-format
`.sq` is used in place. Respect the licence of every database: pass a
converted file only to people covered by the same rights, and never post
licensed content publicly.

**Moving databases to another computer.** **Settings › Reference
databases… › Export databases…** writes everything installed (RRUFF, AMCSD,
XRD databases, CIF folders, your Raman library) into one folder; **Import a
database pack…** on the other PRISM installs it. Share a pack only with
people who hold the same rights to every database in it. Databases cannot
live in this repository (GitHub rejects files over 100 MB).

## Troubleshooting

| Symptom | Fix |
|---|---|
| A workspace is missing from the left rail | Its module is off: **Settings › Modules…** |
| A file is not recognised, or the wrong column is read | **Custom import…** (`Ctrl+I`): choose the parser and the X/Y columns |
| XAS normalisation says Larch is required | Use the source install with `requirements-xas.txt` (Larch is not in the installed apps) |
| **GlassNet predict** is greyed out | Install `requirements-glass.txt` in a source install |
| Fitted widths are half the literature values | The "FWHM" fields of Peak Fitting are HWHM: double them |
| PRISM does not start (Windows) | Run `PRISM.exe --distcheck` from a command prompt in the install folder; it writes `prism_distcheck.log` |
| PRISM does not start (macOS) | Run `/Applications/PRISM.app/Contents/MacOS/PRISM --distcheck` in Terminal; it writes `~/Library/Logs/PRISM/prism_distcheck.log` |
| macOS blocks the first launch | **System Settings › Privacy & Security › Open Anyway** (once), or install with the Terminal line above |
| First launch is slow | The antivirus scans the new files once; later launches take a few seconds |

## For developers

**Tests:** `pip install -r requirements-dev.txt`, then `pytest`.

**User guide:** the in-app help (`core/qt_help.py`) is the single source.
After editing it, run `python tools/make_user_guide.py` to regenerate
`docs/USER_GUIDE.md`.

**Windows build:** `build_exe.bat` builds the PyInstaller folder
`dist/PRISM/` (from `packaging/prism.spec`), runs its off-screen self-test
(`PRISM.exe --distcheck`), then packages an Inno Setup installer and a
portable zip in `dist/`. It needs PyInstaller and Inno Setup 6
(`winget install --id JRSoftware.InnoSetup -e --scope user`).

**macOS build:** `bash packaging/build_mac.sh` builds `dist/PRISM.app` and
its disk image on a Mac (arm64 on Apple silicon, x86_64 on Intel).

**Repository layout:**

- `qt_main.py`: entry point.
- `core/`: main window and modules (`qt_shell.py`), Home page, Library,
  file parsers (`io_universal.py`), project files (`project_io.py`),
  database packs, help (`qt_help.py`), shared widgets and helpers.
- `raman/`: Raman workbench, Raman ID, RRUFF ingest, OMNIC readers, CIF tools.
- `processing/`: Baseline, Calculations, Peak Fitting, Multi-Fit.
- `xrd/`: XRD ID search-match engine and HT-XRD.
- `xas/`: XAS engine, LCF, sample mass.
- `dta/`: thermal analysis.
- `saxs/`: SAXS/WAXS workspace; `saxs/core/` holds the science
  ([docs/SAXS_FITTING.md](docs/SAXS_FITTING.md), API in
  [docs/SAXS_API.md](docs/SAXS_API.md)).
- `glass/`, `figures/`: Glass and Figures workspaces.
- `scripts/`: install/update scripts, database download scripts, the
  headless SAXS pipeline.
- `packaging/`: installer configuration.
- `tests/`: the test suite.

## License

MIT — see [LICENSE](LICENSE). Developed in the NOME group at Washington
State University, with support from the U.S. Department of Energy — see
[NOTICE](NOTICE.md) for details on federally funded software rights.
