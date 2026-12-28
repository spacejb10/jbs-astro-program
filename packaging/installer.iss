; Installer for JB's Astro Program. Built by packaging/build.py, which passes AppVersion, SourceDir, OutputDir and IconFile.
; Installs for the current user, so no administrator password is needed. The user can choose "for all users" instead.
; Datasets, results and settings live in "JBs Vibecoded BS Data" in the user's folder. Neither installing, updating nor
; uninstalling touches them.

[Setup]
AppId={{7A1E5B0C-52B4-4D0E-9C57-3B6D0A8E4F21}
AppName=JB's Astro Program
AppVersion={#AppVersion}
AppVerName=JB's Astro Program {#AppVersion}
AppPublisher=JB
VersionInfoVersion={#AppVersion}
VersionInfoDescription=JB's Astro Program Setup
DefaultDirName={autopf}\JBAP
DefaultGroupName=JB's Astro Program
DisableDirPage=no
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
OutputDir={#OutputDir}
OutputBaseFilename=JBAP Setup {#AppVersion}
SetupIconFile={#IconFile}
UninstallDisplayIcon={app}\JBAP.exe
UninstallDisplayName=JB's Astro Program
Compression=lzma2/normal
SolidCompression=yes
LZMANumBlockThreads=2
WizardStyle=modern
CloseApplications=yes
RestartApplications=no

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"
Name: "startmenuicon"; Description: "Create a &Start Menu shortcut"; GroupDescription: "Shortcuts:"

[InstallDelete]
; An update must not leave libraries of the previous version behind.
Type: filesandordirs; Name: "{app}\_internal"
; Until 1.3.0 the application was called JB's Vibecoded BS: its program file and shortcuts are replaced by the new ones.
Type: files; Name: "{app}\JBs Vibecoded BS.exe"
Type: files; Name: "{autoprograms}\JB's Vibecoded BS.lnk"
Type: files; Name: "{autodesktop}\JB's Vibecoded BS.lnk"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\JB's Astro Program"; Filename: "{app}\JBAP.exe"; AppUserModelID: "JB.VibecodedBS"; Tasks: startmenuicon
Name: "{autodesktop}\JB's Astro Program"; Filename: "{app}\JBAP.exe"; AppUserModelID: "JB.VibecodedBS"; Tasks: desktopicon

[Run]
Filename: "{app}\JBAP.exe"; Description: "Start JB's Astro Program"; Flags: nowait postinstall skipifsilent

[Messages]
ConfirmUninstall=Remove %1 from this computer?%n%nYour datasets, results and settings are kept. They are in the folder "JBs Vibecoded BS Data" in your user folder.
