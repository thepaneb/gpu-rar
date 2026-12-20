; Template Inno Setup 6 para o instalador Windows do gpu-rar portatil.
; Gere antes a pasta dist\gpurar-portatil com tools\empacotar_windows.ps1
; e compile este arquivo com: iscc tools\gpurar.iss
; (o Inno Setup nao e necessario para usar a versao portatil).

#define AppName "gpu-rar"
#define AppVersion "0.2.0"
#define SourceDir "..\dist\gpurar-portatil"

[Setup]
AppId={{8E0D4E4B-6E9B-4B5D-A3E4-6C7B2A1D9F10}
AppName={#AppName}
AppVersion={#AppVersion}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=gpurar-setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\gpu-rar GUI"; Filename: "{app}\gpurar-gui.cmd"
Name: "{group}\gpu-rar CLI"; Filename: "{app}\gpurar.cmd"
Name: "{autodesktop}\gpu-rar GUI"; Filename: "{app}\gpurar-gui.cmd"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Criar atalho na area de trabalho"; GroupDescription: "Atalhos:"

[Run]
Filename: "{app}\gpurar.cmd"; Parameters: "--help"; Description: "Ver ajuda do gpu-rar"; Flags: nowait postinstall skipifsilent
