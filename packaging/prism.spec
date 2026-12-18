# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec of PRISM: an onedir build on Windows (dist/PRISM/PRISM.exe) and on macOS (dist/PRISM.app).

Run from the repository root (build_exe.bat, packaging/build_mac.sh and CI do):
    pyinstaller --noconfirm --clean packaging/prism.spec

The version comes from core/qt_help.py through packaging/specutil.py (Windows version resource, macOS Info.plist).
The exclusion list matters on a shared Python environment: torch, transformers, llvmlite, PyQt5 and other heavyweights
would otherwise be bundled (883 MB unfiltered against about 350 MB). The frozen app leaves out xraylarch and glasspy:
the Larch-based XAS steps and GlassNet predictions need PRISM run from a Python install. glasspy is excluded as a whole
because a build that only excluded torch still bundled torch (246 MB) through glasspy's lightning hook.
"""
import os
import shutil
import sys

sys.path.insert(0, SPECPATH)            # packaging/: specutil
import specutil                         # noqa: E402

from PyInstaller.utils.hooks import collect_data_files, collect_submodules  # noqa: E402

ROOT = str(specutil.ROOT)
VERSION = specutil.version()
PYSIDE6 = specutil.check_pyside6()      # stops the build on a PySide6 release known to crash
print(f"PRISM {VERSION}: PySide6 {PYSIDE6}, Python {sys.version.split()[0]}, {sys.platform}")

ICON_WIN = os.path.join(ROOT, "assets", "prism.ico")
ICON_MAC = None
if sys.platform == "darwin":
    os.makedirs(workpath, exist_ok=True)
    # made from assets/prism_logo.png at every build with sips and iconutil (no .icns is kept in the repository)
    ICON_MAC = str(specutil.make_icns(os.path.join(ROOT, "assets", "prism_logo.png"), os.path.join(workpath, "prism.icns")))

examples = os.path.join(ROOT, "EXAMPLES")
datas = [(os.path.join(ROOT, "assets"), "assets")]
datas += [(os.path.join(examples, f), "EXAMPLES") for f in sorted(os.listdir(examples))
          if os.path.isfile(os.path.join(examples, f))]
# xraydb's SQLite table: without it every scattering factor, SAXS contrast and CIF powder pattern fails
datas += collect_data_files("xraydb")
# numpy >= 2: a frozen app dies on numpy._core._exceptions at startup without the full submodule list; matplotlib loads
# its backends by name at savefig time (a frozen app of the group died at its first PDF/SVG export without them)
hiddenimports = (collect_submodules("numpy") + collect_submodules("sqlalchemy") + collect_submodules("h5py")
                 + ["matplotlib.backends.backend_qtagg", "matplotlib.backends.backend_agg",
                    "matplotlib.backends.backend_pdf", "matplotlib.backends.backend_svg"])

a = Analysis(
    [os.path.join(ROOT, "qt_main.py")],
    pathex=[ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["larch", "glasspy", "wx", "tkinter", "PyQt5", "PyQt6", "IPython", "jupyter", "nbformat", "notebook", "zmq",
              "torch", "transformers", "tokenizers", "llvmlite", "numba", "botocore", "boto3", "lxml", "cryptography",
              "paramiko", "pyarrow", "dask", "lightning", "pytorch_lightning", "pymatgen", "gemmi", "ase", "pytest",
              "pytestqt"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

UPX = sys.platform == "win32"           # UPX breaks the code signature of macOS binaries
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PRISM",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=UPX,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=ICON_WIN if sys.platform == "win32" else ICON_MAC,
    version=specutil.version_info("PRISM.exe") if sys.platform == "win32" else None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=UPX,
    upx_exclude=[],
    name="PRISM",
)

if sys.platform == "win32":
    # next to PRISM.exe: the licence, the install notes and the no-Python database download scripts
    out = os.path.join(DISTPATH, "PRISM")
    shutil.copy2(os.path.join(ROOT, "LICENSE"), os.path.join(out, "LICENSE.txt"))
    shutil.copy2(os.path.join(ROOT, "packaging", "INSTALL.txt"), os.path.join(out, "INSTALL.txt"))
    for script in ("Download-RRUFF-database.bat", "Download-RRUFF-database.ps1", "Download-AMCSD-structures.bat"):
        shutil.copy2(os.path.join(ROOT, "scripts", script), os.path.join(out, script))

if sys.platform == "darwin":
    plist = specutil.plist(VERSION)
    print(f"PRISM {VERSION}: LSMinimumSystemVersion {plist['LSMinimumSystemVersion']} (packaging/min_macos.txt)")
    app = BUNDLE(coll, name="PRISM.app", icon=ICON_MAC, bundle_identifier=specutil.BUNDLE_ID, version=VERSION,
                 info_plist=plist)
