; Inno Setup script for PRISM -- wraps the PyInstaller folder dist\PRISM
; into dist\PRISM-<version>-windows-x64-setup.exe (Start-menu entry, optional
; desktop icon, uninstaller). Compile after PyInstaller, from the repository root:
;
;     "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" /DMyAppVersion=<version> packaging\prism.iss
;
; or run build_exe.bat, which does the whole chain (CI does the same). The
; version (APP_VERSION of core\qt_help.py, printed by
; "py -3.11 packaging\specutil.py version") is passed on the command line so
; this file never carries a stale number.
;
; Per-user by default (no administrator rights needed on a lab computer:
; the app lands in %LOCALAPPDATA%\Programs\PRISM); the wizard offers the
; all-users install when the account can elevate. Silent per-user install:
;     PRISM-<version>-windows-x64-setup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART

#ifndef MyAppVersion
  #error Pass the version: ISCC /DMyAppVersion=<x.y.z> packaging\prism.iss (build_exe.bat does)
#endif
#define MyAppName "PRISM"
#define MyAppPublisher "NOME group, Washington State University"
#define MyAppURL "https://github.com/sams808/PRISM"
#define MyAppExeName "PRISM.exe"
#ifndef SourceDir
  #define SourceDir "..\dist\PRISM"
#endif

[Setup]
AppId={{7C1E2B4A-5D3F-4F8A-9B6C-0E2D7A1F3C55}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
; always write a log (%TEMP%\Setup Log <date>.txt): the rescue of saved fit models reports there
SetupLogging=yes
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename={#MyAppName}-{#MyAppVersion}-windows-x64-setup
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName} {#MyAppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
; Upgrades: the AppId above never changes, so a newer setup finds the installed
; copy by itself, keeps its folder, privileges and tasks, closes a running
; PRISM through the Restart Manager and replaces the files in place (the
; [InstallDelete] section below wipes the previous _internal first). No
; uninstall is needed before installing a newer version.
UsePreviousAppDir=yes
UsePreviousPrivileges=yes
UsePreviousTasks=yes
VersionInfoVersion={#MyAppVersion}
#ifexist "..\assets\prism.ico"
SetupIconFile=..\assets\prism.ico
#endif
#ifexist "..\LICENSE"
LicenseFile=..\LICENSE
#endif
#ifexist "INSTALL.txt"
InfoBeforeFile=INSTALL.txt
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
; wipe the previous version's _internal before laying down the new one: an
; overwrite install leaves files the new version no longer ships. The
; user's databases, projects and settings live elsewhere (%USERPROFILE%\
; .raman_cache, the registry) and are never touched. Fit models saved by
; older versions of PRISM sat in _internal\param_models: the [Code] section
; copies them to %USERPROFILE%\.prism\param_models before this wipe, and
; refuses the update if one of them cannot be copied.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{#MyAppName} install notes"; Filename: "{app}\INSTALL.txt"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Code]
// Older versions of the packaged app saved Peak Fitting models (recipes) in
// {app}\_internal\param_models, the folder [InstallDelete] wipes at every
// upgrade. Later versions keep them in %USERPROFILE%\.prism\param_models.
//
// PrepareToInstall runs before anything is installed or deleted. Every model
// is copied to the per-user folder and the copy is compared with the original.
// A model of the same name with other content is kept beside it as
// "name (2).json". If one model cannot be made safe, the update is REFUSED
// with a message and nothing is changed: a rescue that only logged its
// failure would let [InstallDelete] delete the originals.
function SameFileContent(const A, B: String): Boolean;
var
  SA, SB: AnsiString;
begin
  Result := LoadStringFromFile(A, SA) and LoadStringFromFile(B, SB) and (SA = SB);
end;

function RescueFitModels(): String;
var
  Src, Home, Dst, Source, Target, Stem, Failed: String;
  FindRec: TFindRec;
  N: Integer;
begin
  Result := '';
  Src := ExpandConstant('{app}\_internal\param_models');
  if not DirExists(Src) then
    exit;
  if not FindFirst(Src + '\*.json', FindRec) then
    exit;
  Failed := '';
  Home := GetEnv('USERPROFILE');
  Dst := Home + '\.prism\param_models';
  try
    if (Home = '') or not ForceDirectories(Dst) then
      Failed := 'the folder ' + Dst + ' could not be created'
    else
      repeat
        Source := Src + '\' + FindRec.Name;
        Stem := Copy(FindRec.Name, 1, Length(FindRec.Name) - 5);
        Target := Dst + '\' + Stem + '.json';
        N := 1;
        while FileExists(Target) and (not SameFileContent(Source, Target)) and (N < 100) do
        begin
          N := N + 1;
          Target := Dst + '\' + Stem + ' (' + IntToStr(N) + ').json';
        end;
        if FileExists(Target) then
        begin
          if not SameFileContent(Source, Target) then
          begin
            if Failed <> '' then Failed := Failed + ', ';
            Failed := Failed + FindRec.Name;
          end;
        end
        else if FileCopy(Source, Target, True) and SameFileContent(Source, Target) then
          Log('PRISM: fit model kept: ' + Target)
        else
        begin
          DeleteFile(Target);
          if Failed <> '' then Failed := Failed + ', ';
          Failed := Failed + FindRec.Name;
        end;
      until not FindNext(FindRec);
  finally
    FindClose(FindRec);
  end;
  if Failed <> '' then
  begin
    Log('PRISM: update refused, fit models not safe: ' + Failed);
    Result := 'PRISM was not updated, and nothing was changed.' + #13#10 + #13#10 +
              'The fit models saved with the installed version are in' + #13#10 + Src + #13#10 +
              'and an update replaces that folder. They could not be copied to ' + Dst +
              ' (' + Failed + ').' + #13#10 + #13#10 +
              'Move that param_models folder somewhere else (the Desktop, for example), ' +
              'then run this installer again.';
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := RescueFitModels();
end;
