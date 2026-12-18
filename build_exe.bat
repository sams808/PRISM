@echo off
rem One-command Windows release of PRISM:
rem   1. PyInstaller  -> dist\PRISM\PRISM.exe (+ _internal\), from packaging\prism.spec; the spec also puts
rem                      LICENSE.txt, INSTALL.txt and the no-Python database scripts next to the exe
rem   2. self-test     dist\PRISM\PRISM.exe --distcheck (must exit 0)
rem   3. Inno Setup   -> dist\PRISM-<version>-windows-x64-setup.exe
rem   4. zip          -> dist\PRISM-<version>-windows-x64.zip (portable)
rem Run from anywhere; it works in the repository root. Pass --no-pause when
rem calling it from a script. CI builds the same files with the same spec
rem (.github\workflows\ci.yml); macOS builds use packaging\build_mac.sh.
rem
rem The exclusion list in packaging\prism.spec matters: the shared Python
rem environment contains torch, transformers, llvmlite, PyQt5 and other
rem heavyweights that would otherwise be silently bundled (883 MB unfiltered
rem vs ~350 MB). The exe excludes xraylarch AND glasspy: Larch-dependent XAS
rem steps and GlassNet predictions need a Python install + PRISM.bat.
rem The spec stops the build when the installed PySide6 is a release known
rem to crash (6.12.0, 6.12.1: see packaging\specutil.py).
setlocal
cd /d "%~dp0"
set "NOPAUSE=%1"

set "VERFILE=%TEMP%\prism_build_version.txt"
py -3.11 packaging\specutil.py version > "%VERFILE%" || goto :fail
set /p VER=<"%VERFILE%"
del "%VERFILE%" >nul 2>&1
if "%VER%"=="" (
  echo could not read APP_VERSION from core\qt_help.py
  goto :fail
)
echo [1/4] PyInstaller, PRISM %VER%
py -3.11 -m PyInstaller --noconfirm --clean packaging\prism.spec
if errorlevel 1 goto :fail

echo [2/4] self-test: dist\PRISM\PRISM.exe --distcheck
if exist dist\PRISM\prism_distcheck.log del dist\PRISM\prism_distcheck.log
dist\PRISM\PRISM.exe --distcheck
if errorlevel 1 (
  echo distcheck FAILED -- see dist\PRISM\prism_distcheck.log
  type dist\PRISM\prism_distcheck.log
  goto :fail
)
type dist\PRISM\prism_distcheck.log

echo [3/4] Inno Setup
set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" (
  echo Inno Setup not found; install it with
  echo     winget install --id JRSoftware.InnoSetup -e --scope user
  goto :fail
)
"%ISCC%" /Q /DMyAppVersion=%VER% packaging\prism.iss
if errorlevel 1 goto :fail

echo [4/4] zip
powershell -NoProfile -Command "Compress-Archive -Path 'dist\PRISM' -DestinationPath 'dist\PRISM-%VER%-windows-x64.zip' -CompressionLevel Optimal -Force"
if errorlevel 1 goto :fail

echo.
echo done:
dir /b dist\PRISM-%VER%-windows-x64-setup.exe dist\PRISM-%VER%-windows-x64.zip
if not "%NOPAUSE%"=="--no-pause" pause
exit /b 0

:fail
echo Build failed.
if not "%NOPAUSE%"=="--no-pause" pause
exit /b 1
