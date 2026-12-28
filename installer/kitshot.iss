; Kitshot's Windows installer (Phase 13), for Inno Setup 6. The release workflow builds it:
;
;   iscc /DVersion=0.1.0 /DStage=build\stage /DOutput=build\dist installer\kitshot.iss
;
; Stage is installer/stage.py's folder: the release payload (the same files an update in place
; writes), .bin\uv.exe and kitshot.ico (Kitshot's icon, Phase 17c).
;
; Per user, no administrator: the app goes to %LOCALAPPDATA%\Kitshot, as its data folder must be
; writable (not Program Files). A copy installed before Phase 17o stays in %LOCALAPPDATA%\facegen
; (UsePreviousAppDir): its data is there, and the app never depends on the folder's name.
; Python, PyTorch and the models are not in it: they would make a 15 GB installer, so Start.bat
; fetches them at the first start (asking before the models).
; The shortcuts start Start.bat; once the first setup has made .venv, `kitshot launch` points
; them at the app itself (desktop/shortcuts.py, refresh), so later starts show no console.
; Uninstalling removes the program and .venv\, then asks in one window what else goes (user,
; 2026-11-29): FM27's graphics\kitshot\, Kitshot's data
; folder, its models in the Hugging Face cache and uv's download cache, each with its size
; (`python -m kitshot.setup.cleanup`). A silent uninstall keeps them all.
;
; Saved as UTF-8 with a byte-order mark, so Inno Setup reads the Korean texts as UTF-8.

#ifndef Version
  #error Pass the version: iscc /DVersion=<major.minor.patch> installer\kitshot.iss
#endif
#ifndef Stage
  #define Stage "..\build\stage"
#endif
#ifndef Output
  #define Output "..\build\dist"
#endif
#define KoreanIsl AddBackslash(CompilerPath) + "Languages\Korean.isl"

[Setup]
; Never change AppId: an install of a newer version finds and replaces the older one by it.
AppId={{328123DD-8BAD-4773-B1A0-9BC0E40350F2}
AppName=Kitshot
AppVersion={#Version}
AppVerName=Kitshot {#Version}
AppPublisher=Kitshot
AppPublisherURL=https://github.com/junepaykim/kitshot
AppSupportURL=https://github.com/junepaykim/kitshot/issues
AppUpdatesURL=https://github.com/junepaykim/kitshot/releases
VersionInfoVersion={#Version}
; New installs only: an upgrade keeps the previous folder (UsePreviousAppDir), which before
; Phase 17o was {localappdata}\facegen.
DefaultDirName={localappdata}\Kitshot
DisableDirPage=auto
DisableProgramGroupPage=yes
UsePreviousAppDir=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir={#Output}
OutputBaseFilename=Kitshot-setup-{#Version}
SetupIconFile={#Stage}\kitshot.ico
UninstallDisplayIcon={app}\kitshot.ico
UninstallDisplayName=Kitshot
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
; Setup and the uninstaller check the mutex held by desktop/shell.py before replacing files.
AppMutex=kitshot-app
CloseApplications=no

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
#if FileExists(KoreanIsl)
Name: "ko"; MessagesFile: "compiler:Languages\Korean.isl"
#endif

[CustomMessages]
en.DesktopIcon=Create a desktop shortcut
en.StartNow=Start Kitshot now (the first start sets up Python and its libraries, about 3 GB)
en.UpdateShortcut=Update Kitshot
en.CleanupTitle=Remove Kitshot
en.CleanupIntro=Kitshot and its Python setup are being removed. Choose what else to delete.
en.CleanupPack=Kitshot's pictures in FM27
en.CleanupPackNote=Only the graphics\kitshot folder. FM27 shows its own photos again.
en.CleanupData=Pictures, database and settings
en.CleanupDataNote=%1. Leave it to keep them for a later install.
en.CleanupModels=Downloaded picture models
en.CleanupModelsNote=Only Kitshot's models in %1. Other programs' models stay.
en.CleanupQuantized=Local Z-Image conversion cache
en.CleanupQuantizedNote=%1. Included in app data. Keeps original model downloads and portraits.
en.CleanupCache=Python download cache (uv)
en.CleanupCacheNote=%1. Other programs that use uv download their files again when needed.
en.CleanupContinue=Continue
en.CleanupChecking=Checking what Kitshot keeps on this PC...
en.CleanupRunning=Deleting what you chose...
en.CleanupFailed=These could not be deleted. You can delete them yourself:%n%n%1
en.RuntimeTitle=Microsoft Visual C++ runtime
en.RuntimeNote=Kitshot needs it to draw pictures. Windows asks for permission to install it.
en.RuntimeFailed=The Microsoft Visual C++ runtime was not installed. Kitshot needs it to draw pictures.%n%nInstall it later from %1, then start Kitshot again.
#if FileExists(KoreanIsl)
ko.DesktopIcon=바탕 화면에 바로 가기 만들기
ko.StartNow=지금 Kitshot 시작(처음 시작할 때 Python과 라이브러리 약 3GB를 설치합니다)
ko.UpdateShortcut=Kitshot 업데이트
ko.CleanupTitle=Kitshot 제거
ko.CleanupIntro=Kitshot과 Python 환경을 지웁니다. 함께 지울 항목을 고르세요.
ko.CleanupPack=FM27에 넣은 Kitshot 그림
ko.CleanupPackNote=graphics\kitshot 폴더만 지웁니다. FM27은 원래 사진을 다시 보여 줍니다.
ko.CleanupData=그림, 데이터베이스와 설정
ko.CleanupDataNote=%1. 나중에 다시 설치할 때 쓰려면 그대로 두세요.
ko.CleanupModels=내려받은 그림 모델
ko.CleanupModelsNote=%1 안의 Kitshot 모델만 지웁니다. 다른 프로그램의 모델은 남습니다.
ko.CleanupQuantized=Z-Image 로컬 변환 캐시
ko.CleanupQuantizedNote=%1. 앱 데이터에 포함된 용량입니다. 원본 모델과 초상화는 그대로 둡니다.
ko.CleanupCache=Python 다운로드 캐시(uv)
ko.CleanupCacheNote=%1. uv를 쓰는 다른 프로그램은 필요할 때 다시 내려받습니다.
ko.CleanupContinue=계속
ko.CleanupChecking=Kitshot이 이 PC에 둔 파일을 확인하는 중...
ko.CleanupRunning=고른 항목을 지우는 중...
ko.CleanupFailed=다음 항목은 지우지 못했습니다. 직접 지우셔도 됩니다.%n%n%1
ko.RuntimeTitle=Microsoft Visual C++ 런타임
ko.RuntimeNote=그림을 그리려면 필요합니다. 설치할 때 Windows가 권한을 묻습니다.
ko.RuntimeFailed=Microsoft Visual C++ 런타임을 설치하지 못했습니다. 그림을 그리려면 필요합니다.%n%n나중에 %1 에서 설치한 뒤 Kitshot을 다시 시작하세요.
#endif

[Tasks]
Name: "desktopicon"; Description: "{cm:DesktopIcon}"

[InstallDelete]
; Installing over an older version: its source goes first, so no module it no longer has stays.
Type: filesandordirs; Name: "{app}\src"

[Files]
Source: "{#Stage}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{userprograms}\Kitshot"; Filename: "{app}\Start.bat"; WorkingDir: "{app}"; IconFilename: "{app}\kitshot.ico"; Comment: "Kitshot: anime or photo portraits for FM27's players"
Name: "{userprograms}\{cm:UpdateShortcut}"; Filename: "{app}\Start.bat"; Parameters: "--update"; WorkingDir: "{app}"; IconFilename: "{app}\kitshot.ico"
Name: "{userdesktop}\Kitshot"; Filename: "{app}\Start.bat"; WorkingDir: "{app}"; IconFilename: "{app}\kitshot.ico"; Comment: "Kitshot: anime or photo portraits for FM27's players"; Tasks: desktopicon

[Run]
Filename: "{app}\Start.bat"; Description: "{cm:StartNow}"; WorkingDir: "{app}"; Flags: postinstall nowait shellexec skipifsilent

[UninstallDelete]
; What the first start made beside the installed files: Python's environment and caches.
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\.bin"
Type: filesandordirs; Name: "{app}\src"
Type: filesandordirs; Name: "{app}\native"
; Shortcuts created by Start with Windows and Start.bat --shortcut.
Type: files; Name: "{userstartup}\Kitshot.lnk"
Type: files; Name: "{userdesktop}\Kitshot.lnk"
Type: files; Name: "{userprograms}\Kitshot.lnk"

[Code]
{ BUG-012: PyTorch's DLLs need a Microsoft Visual C++ runtime from late 2023 or later
  (torch_cpu.dll imports vcruntime140_threads.dll), which neither PyTorch nor Python ships. Setup
  itself needs no administrator, so only a PC whose System32 lacks one of these files sees
  anything: the download, then Windows' administrator prompt. A PC that has them sees nothing
  new, and so does a silent install. The names are setup/hardware.py's VC_RUNTIME_DLLS. }
const
  RuntimeUrl = 'https://aka.ms/vc14/vc_redist.x64.exe';

var
  RuntimePage: TDownloadWizardPage;

function RuntimeMissing(): Boolean;
begin
  Result := not (FileExists(ExpandConstant('{sys}\vcruntime140.dll'))
    and FileExists(ExpandConstant('{sys}\vcruntime140_1.dll'))
    and FileExists(ExpandConstant('{sys}\vcruntime140_threads.dll'))
    and FileExists(ExpandConstant('{sys}\msvcp140.dll'))
    and FileExists(ExpandConstant('{sys}\msvcp140_atomic_wait.dll')));
end;

procedure InitializeWizard();
begin
  RuntimePage := CreateDownloadPage(CustomMessage('RuntimeTitle'), CustomMessage('RuntimeNote'), nil);
end;

{ After Ready, before the files: Microsoft's redistributable over HTTPS, run elevated (Windows
  shows its publisher). Any failure, a declined prompt included, is told once and setup goes on:
  Kitshot's graphics card check names the runtime again. }
function NextButtonClick(CurPageID: Integer): Boolean;
var
  Code: Integer;
begin
  Result := True;
  if (CurPageID <> wpReady) or WizardSilent() or not RuntimeMissing() then
    Exit;
  RuntimePage.Clear;
  RuntimePage.Add(RuntimeUrl, 'vc_redist.x64.exe', '');
  RuntimePage.Show;
  try
    try
      RuntimePage.Download;
      if not ShellExec('runas', ExpandConstant('{tmp}\vc_redist.x64.exe'),
                       '/install /passive /norestart', '', SW_SHOW, ewWaitUntilTerminated, Code) then
        Log('Visual C++ runtime not started: ' + SysErrorMessage(Code))
      else
        Log('Visual C++ runtime installer exit code: ' + IntToStr(Code));
    except
      Log('Visual C++ runtime download failed: ' + GetExceptionMessage);
    end;
  finally
    RuntimePage.Hide;
  end;
  if RuntimeMissing() then
    MsgBox(FmtMessage(CustomMessage('RuntimeFailed'), [RuntimeUrl]), mbInformation, MB_OK);
end;

{ What else the uninstaller deletes (user, 2026-11-29). Kitshot itself lists the items with their
  sizes (`python -m kitshot.setup.cleanup --out FILE`: one line per item, key TAB size TAB folder)
  and deletes those ticked but the data folder, which goes here once the program is gone. The
  pack is only graphics\kitshot, the models only Kitshot's repositories in
  the Hugging Face cache, the cache uv's whole download cache. Without .venv (a first start that
  never finished) only the data folder is offered, as before. }
const
  PackItem = 0;
  DataItem = 1;
  ModelsItem = 2;
  CacheItem = 3;
  QuantizedItem = 4;
  LastItem = 4;

var
  ItemFound: array[0..4] of Boolean;
  ItemChosen: array[0..4] of Boolean;
  ItemSize: array[0..4] of String;
  ItemWhere: array[0..4] of String;

function ItemKey(I: Integer): String;
begin
  case I of
    PackItem: Result := 'pack';
    DataItem: Result := 'data';
    ModelsItem: Result := 'models';
    QuantizedItem: Result := 'quantized-cache';
  else
    Result := 'python-cache';
  end;
end;

function ItemName(I: Integer): String;
begin
  case I of
    PackItem: Result := CustomMessage('CleanupPack');
    DataItem: Result := CustomMessage('CleanupData');
    ModelsItem: Result := CustomMessage('CleanupModels');
    QuantizedItem: Result := CustomMessage('CleanupQuantized');
  else
    Result := CustomMessage('CleanupCache');
  end;
end;

function ItemNote(I: Integer): String;
begin
  case I of
    PackItem: Result := CustomMessage('CleanupPackNote');
    DataItem: Result := FmtMessage(CustomMessage('CleanupDataNote'), [ItemWhere[I]]);
    ModelsItem: Result := FmtMessage(CustomMessage('CleanupModelsNote'), [ItemWhere[I]]);
    QuantizedItem: Result := FmtMessage(CustomMessage('CleanupQuantizedNote'), [ItemWhere[I]]);
  else
    Result := FmtMessage(CustomMessage('CleanupCacheNote'), [ItemWhere[I]]);
  end;
end;

{ The first tab-separated field of S, which loses it. }
function NextField(var S: String): String;
var
  P: Integer;
begin
  P := Pos(#9, S);
  if P = 0 then
  begin
    Result := S;
    S := '';
  end
  else
  begin
    Result := Copy(S, 1, P - 1);
    S := Copy(S, P + 1, Length(S));
  end;
end;

function KeyIndex(const Key: String): Integer;
var
  I: Integer;
begin
  Result := -1;
  for I := 0 to LastItem do
    if ItemKey(I) = Key then
      Result := I;
end;

procedure SetStatus(const Text: String);
begin
  UninstallProgressForm.StatusLabel.Caption := Text;
end;

{ Kitshot's own list: what is there, how big, and where. }
procedure ReadItems(const Python, ListFile: String);
var
  Lines: TArrayOfString;
  Line: String;
  I, K, Code: Integer;
begin
  DeleteFile(ListFile);
  if not Exec(Python, '-m kitshot.setup.cleanup --out "' + ListFile + '"', ExpandConstant('{app}'),
              SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then
    Exit;
  if not LoadStringsFromFile(ListFile, Lines) then
    Exit;
  for I := 0 to GetArrayLength(Lines) - 1 do
  begin
    Line := Lines[I];
    K := KeyIndex(NextField(Line));
    if K >= 0 then
    begin
      ItemFound[K] := True;
      ItemSize[K] := NextField(Line);
      ItemWhere[K] := NextField(Line);
    end;
  end;
end;

{ One window of check boxes. Closed with x: nothing optional goes. }
procedure ChooseItems();
var
  Form: TSetupForm;
  Intro: TNewStaticText;
  Boxes: array[0..4] of TNewCheckBox;
  Notes: array[0..4] of TNewStaticText;
  ContinueButton: TNewButton;
  I, Y, Inner: Integer;
  Caption: String;
begin
  Form := CreateCustomForm(ScaleX(460), ScaleY(320), False, False);
  try
    Form.Caption := CustomMessage('CleanupTitle');
    Inner := Form.ClientWidth - ScaleX(2 * 16);
    Intro := TNewStaticText.Create(Form);
    Intro.Left := ScaleX(16);
    Intro.Top := ScaleY(16);
    Intro.WordWrap := True;
    Intro.Caption := CustomMessage('CleanupIntro');
    Intro.Width := Inner;
    Intro.Parent := Form;
    Intro.AdjustHeight;
    Y := Intro.Top + Intro.Height + ScaleY(14);
    for I := 0 to LastItem do
      if ItemFound[I] then
      begin
        Caption := ItemName(I);
        if ItemSize[I] <> '' then
          Caption := Caption + ' (' + ItemSize[I] + ')';
        Boxes[I] := TNewCheckBox.Create(Form);
        Boxes[I].Left := ScaleX(16);
        Boxes[I].Top := Y;
        Boxes[I].Width := Inner;
        Boxes[I].Height := ScaleY(17);
        Boxes[I].Caption := Caption;
        Boxes[I].Checked := ItemChosen[I];
        Boxes[I].Parent := Form;
        Y := Y + Boxes[I].Height + ScaleY(2);
        Notes[I] := TNewStaticText.Create(Form);
        Notes[I].Left := ScaleX(34);
        Notes[I].Top := Y;
        Notes[I].WordWrap := True;
        Notes[I].Caption := ItemNote(I);
        Notes[I].Width := Inner - ScaleX(18);
        Notes[I].Parent := Form;
        Notes[I].AdjustHeight;
        Y := Y + Notes[I].Height + ScaleY(12);
      end;
    ContinueButton := TNewButton.Create(Form);
    ContinueButton.Caption := CustomMessage('CleanupContinue');
    ContinueButton.Height := ScaleY(23);
    ContinueButton.Width := Form.CalculateButtonWidth([ContinueButton.Caption]);
    ContinueButton.Left := Form.ClientWidth - ScaleX(16) - ContinueButton.Width;
    ContinueButton.Top := Y + ScaleY(4);
    ContinueButton.ModalResult := mrOk;
    ContinueButton.Default := True;
    ContinueButton.Parent := Form;
    Form.ClientHeight := ContinueButton.Top + ContinueButton.Height + ScaleY(16);
    Form.ActiveControl := ContinueButton;
    Form.FlipAndCenterIfNeeded(True, UninstallProgressForm, False);
    if Form.ShowModal() = mrOk then
    begin
      { Boxes holds only the items found. }
      for I := 0 to LastItem do
        if ItemFound[I] then
          ItemChosen[I] := Boxes[I].Checked
        else
          ItemChosen[I] := False;
    end
    else
    begin
      for I := 0 to LastItem do
        ItemChosen[I] := False;
    end;
  finally
    Form.Free();
  end;
end;

{ Kitshot deletes the pack, the models and uv's cache; the items it could not delete, named. }
function RemoveChosen(const Python, ResultFile: String): String;
var
  Keys, Line, Where: String;
  Lines: TArrayOfString;
  I, K, Code: Integer;
begin
  Result := '';
  Keys := '';
  for I := 0 to LastItem do
    if ItemChosen[I] and (I <> DataItem) then
    begin
      if Keys <> '' then
        Keys := Keys + ',';
      Keys := Keys + ItemKey(I);
    end;
  if Keys = '' then
    Exit;
  DeleteFile(ResultFile);
  if Exec(Python, '-m kitshot.setup.cleanup --remove ' + Keys + ' --yes --out "' + ResultFile + '"',
          ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0) then
    Exit;
  if LoadStringsFromFile(ResultFile, Lines) and (GetArrayLength(Lines) > 0) then
  begin
    for I := 0 to GetArrayLength(Lines) - 1 do
    begin
      Line := Lines[I];
      K := KeyIndex(NextField(Line));
      if (NextField(Line) = 'failed') and (K >= 0) then
      begin
        Where := NextField(Line);
        if Where = '' then
          Where := ItemWhere[K];
        Result := Result + ItemName(K) + ': ' + Where + #13#10;
      end;
    end;
  end
  else
  begin
    { Kitshot did not say: name everything it was asked to delete. }
    for I := 0 to LastItem do
      if ItemChosen[I] and (I <> DataItem) then
        Result := Result + ItemName(I) + ': ' + ItemWhere[I] + #13#10;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Python, Failed: String;
  I: Integer;
begin
  if CurUninstallStep = usUninstall then
  begin
    for I := 0 to LastItem do
    begin
      ItemFound[I] := False;
      ItemChosen[I] := False;
      ItemSize[I] := '';
      ItemWhere[I] := '';
    end;
    { A silent uninstall keeps them all. }
    if UninstallSilent then
      Exit;
    Python := ExpandConstant('{app}\.venv\Scripts\python.exe');
    if FileExists(Python) then
    begin
      SetStatus(CustomMessage('CleanupChecking'));
      ReadItems(Python, ExpandConstant('{tmp}\kitshot-cleanup.txt'));
    end;
    if not ItemFound[DataItem] and DirExists(ExpandConstant('{app}\data')) then
    begin
      ItemFound[DataItem] := True;
      ItemWhere[DataItem] := ExpandConstant('{app}\data');
    end;
    { User, 2026-11-29 (decisions.md): what can be downloaded again is ticked, the user's
      pictures are not. }
    ItemChosen[ModelsItem] := ItemFound[ModelsItem];
    ItemChosen[CacheItem] := ItemFound[CacheItem];
    if not (ItemFound[PackItem] or ItemFound[DataItem] or ItemFound[ModelsItem]
            or ItemFound[CacheItem] or ItemFound[QuantizedItem]) then
      Exit;
    ChooseItems();
    if FileExists(Python) then
    begin
      SetStatus(CustomMessage('CleanupRunning'));
      Failed := RemoveChosen(Python, ExpandConstant('{tmp}\kitshot-cleanup-result.txt'));
      SetStatus('');
      if Failed <> '' then
        MsgBox(FmtMessage(CustomMessage('CleanupFailed'), [Failed]), mbError, MB_OK);
    end;
  end;
  if (CurUninstallStep = usPostUninstall) and ItemChosen[DataItem] then
  begin
    DelTree(ExpandConstant('{app}\data'), True, True, True);
    DeleteFile(ExpandConstant('{app}\config\local.toml'));
    RemoveDir(ExpandConstant('{app}\config'));
    RemoveDir(ExpandConstant('{app}'));
  end;
end;
