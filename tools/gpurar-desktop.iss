; Instalador Inno Setup (7/6) do gpu-rar desktop nativo (Tauri + CLI nativa).
; Gere antes a pasta dist\gpurar-desktop com tools\build_desktop.ps1
; e compile com tools\compilar_instalador.ps1 (ou: iscc tools\gpurar-desktop.iss).

#define AppName "gpu-rar desktop"
#define AppVersion "0.2.0"
#define SourceDir "..\dist\gpurar-desktop"
#define AppIcon "..\desktop\src-tauri\icons\icon.ico"

[Setup]
AppId={{7C3B5E6A-2D4F-4C1E-9B7A-5E8D1F2A3C4B}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=gpu-rar
DefaultDirName={autopf}\gpu-rar desktop
DefaultGroupName=gpu-rar
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=gpurar-desktop-setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile={#AppIcon}
UninstallDisplayIcon={app}\gpurar-desktop.exe
VersionInfoVersion={#AppVersion}
VersionInfoDescription=Instalador do gpu-rar desktop
VersionInfoProductName={#AppName}

[Languages]
Name: "brazilianportuguese"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Criar atalho na área de trabalho"; GroupDescription: "Atalhos:"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\gpu-rar desktop"; Filename: "{app}\gpurar-desktop.exe"; WorkingDir: "{app}"
Name: "{group}\gpu-rar CLI nativa (gpurar-native)"; Filename: "{app}\gpurar-native.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\gpu-rar desktop"; Filename: "{app}\gpurar-desktop.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\gpurar-desktop.exe"; Description: "Abrir gpu-rar desktop"; Flags: nowait postinstall skipifsilent
