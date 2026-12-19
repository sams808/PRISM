PRISM 2.10.0 — the Thermal page reworked for first-time users, macOS builds with a one-line install, rewritten manuals, and continuous integration on Windows, macOS and Linux.

## Thermal (DTA / DSC) page

- One bar at the top of the page for what every tab works on: **Open…**, the **File** list, the **Scan** list (the whole run or one segment), the **°C / K** switch, **Advanced** and **Guide**. The file and scan selectors used to sit inside the Tg tab, so they were out of sight on the other tabs.
- **Easy / Advanced.** The page starts in Easy mode, which shows what a first Tg needs. **Advanced** (or Ctrl+Shift+A) shows the X column, the derivative source, the plot options, hand-set baselines, segment detection and batch snapshots. The switch only shows or hides settings; a hidden setting that is acting is named in the Tg box. The choice is remembered.
- **Select on plot**: drag across the Tg step and the window is set and Tg computed. The window fields show their unit.
- The result starts with one large line: Tg for the selected method, followed by "ok" or "check below". All three methods, the baselines used and every check stay listed under it, and the text can be selected and copied.
- Tabs renamed: **Peaks / area** (was "Calculs"), **Kinetics** (was "Rate series"), **Export** (was "Export / Batch"). The methods read **Parallel tangent**, **Double tangent**, **|dY| max**, each with a tooltip saying what it constructs.
- **Program** tab: the findings are counted on one amber line that opens on a click, instead of four red paragraphs above the tables. They are measured facts to check before quoting a rate, not errors. A `.mth` that does not match the data still opens by itself.
- **Kinetics** tab: the three steps are numbered (rows, measure, fit); files dropped on the tab become rows of the series (one specimen per rate). The checks on the series are counted on one line at the top of the tab and open on a click; listed whole, they pushed the three steps below the bottom of the window on a cyclic run.
- The control panel takes the width its content needs with the fonts of the computer, so nothing is cut off on macOS or Linux, whose fonts are wider than those of Windows. Lists (signal, scan, model) keep their closed width whatever they contain and open wide enough to read every entry.
- The status line says what was read (file, number of points and columns) and when a Tg has been computed; it used to stay on "Cleared results.".
- **The plot opens on the curve.** The Tg window and the baselines no longer stretch the axes: a window typed as 350–700 over a curve that ends at 389 °C left the curve in the left half of the plot, and the baselines doubled the height of the Y axis.
- **Drag across the plot to zoom on a region**; the vertical scale is fitted to what is in it. Double-click to see everything again. Right-click adds **Zoom on the Tg window** and **Show everything**. The toolbar's rectangle, pan, back and forward work as before. A zoom is kept when a Tg is computed, and the view starts again on another scan, signal or unit (a region kept in °C was off the plot in K).
- **The derivative rescales itself.** With **Show dY**, the scale of the derivative axis follows the region shown, whatever changes it: a drag, the toolbar, a redraw. A rectangle drawn with the toolbar's zoom used to be applied to that axis too and sent the derivative off the plot. The signal drawn behind the whole-run picture follows in the same way.
- The Tg box on the plot goes to the top corner the curves leave free.
- On the whole-run picture the caption no longer covers the segment numbers, and the number of a segment that is zoomed out of view is no longer written beside the axes.
- A step hint on each task tab, a tooltip on every control, and a hint on the empty plot. A thermal export dropped on the page opens there.
- Right-click the plot to save the figure, copy the image or reset the view; right-click a table to copy rows for a spreadsheet.
- The mouse wheel no longer changes a list or a field while the panel is being scrolled.
- The "Explicit" checkbox, which had no effect, is no longer shown.
- The Tg, peak, kinetics and export calculations are unchanged.

## All pages

- Plots fill their pane: an empty band under every plot took up to a third of the height.
- Dark mode: the alternate rows of tables were white with pale text.
- The first font of the interface exists on each system (Segoe UI on Windows, Helvetica Neue on macOS, DejaVu Sans on Linux).
- The icons of the plot toolbar and the radio buttons are drawn in the colours of the theme. They took the colours of the system instead: on a computer in light mode, PRISM's dark theme showed black toolbar icons on a dark bar, and on a dark-mode computer the light theme hid the unticked radio buttons.
- Scroll bars are drawn in the colours of the theme (a plain track and a rounded handle) in place of the hatched bars of the classic Windows style.
- XAS: the Athena `.prj` export failed without a message on a new installation from source (`requirements-xas.txt`): Larch needs the `six` package without declaring it, and it no longer arrived with the other packages. It is now installed with Larch.

## Saved fit models survive an update

- The installed application saved Peak Fitting models inside its own `_internal` folder, which every update replaces: models saved in 2.9.0 or earlier were lost at each update. They are now kept in `.prism/param_models` in the user's home folder, and the installer copies existing models there before it replaces anything; when a model cannot be copied, the update stops with a message and changes nothing. The application makes the same copy at its first start (portable zip, macOS). No model is overwritten: one of the same name with other content is kept beside it as `name (2)`. Running from source still uses the repository's `param_models` folder.

## macOS

- PRISM is built for Apple silicon and Intel Macs (macOS 14 or later) and installs with one Terminal command, given below with the downloads.
- On macOS the logs of the self-test and of the database downloads go to `~/Library/Logs/PRISM`, and the packaged app uses the system's certificates for its downloads.

## Installers and releases

- Every release carries a Windows installer, a portable Windows zip, two macOS disk images and their SHA-256 checksums, all built and tested by the same automated run.
- Files are named `PRISM-<version>-windows-x64-setup.exe`, `PRISM-<version>-windows-x64.zip`, `PRISM-<version>-macos-arm64.dmg` and `PRISM-<version>-macos-x86_64.dmg`.

## Manuals

- The quick-start guide (F1) starts with five steps from installation to a saved project, then gives every workspace the same short pattern: what it is for, what is needed, numbered steps with the on-screen labels, how to read the result, what to watch out for. It ends with troubleshooting, a glossary and the shortcuts.
- The module guides (Help › Module guides) follow one outline: what you need, step by step, reading the result, common problems, in depth. The Thermal guide is new and opens from the page's **Guide** button.
- `docs/USER_GUIDE.md` is generated from the same text and now includes the module guides. `README.md` and the installation notes are rewritten.

## For developers

- Continuous integration runs the test suite on Windows, macOS and Linux, builds the Windows installer and both macOS disk images, and tests each of them: self-test of the packaged application, silent install, update over an installed copy, uninstall, and launch from the disk image.
- A `v*` tag prepares a draft release with the four files, the checksums and these notes.
