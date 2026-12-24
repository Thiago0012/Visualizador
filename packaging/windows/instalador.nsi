; Instalador do LQCViw para Windows 10 e 11 de 64 bits. Instala só para o usuário, sem pedir senha de administrador.
Unicode true
!include MUI2.nsh
!include LogicLib.nsh
!include x64.nsh
!include WinVer.nsh
!include FileFunc.nsh
Name "LQCViw"
BrandingText "LQCViw ${VERSAO}"
OutFile "${SAIDA}"
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\Programs\LQCViw"
InstallDirRegKey HKCU "Software\LQC\LQCViw-instalador" "Pasta"
!ifndef RAPIDO
SetCompressor /SOLID lzma
SetCompressorDictSize 64
!else
SetCompressor zlib
!endif
VIProductVersion "${NUMERO}"
VIAddVersionKey ProductName "LQCViw"
VIAddVersionKey FileDescription "Instalador do LQCViw"
VIAddVersionKey FileVersion "${VERSAO}"
VIAddVersionKey ProductVersion "${VERSAO}"
VIAddVersionKey LegalCopyright "Laboratório de Química Computacional"
!define DESINSTALAR "Software\Microsoft\Windows\CurrentVersion\Uninstall\LQCViw"
!define MUI_ICON "${ORIGEM}/lqcviw.ico"
!define MUI_UNICON "${ORIGEM}/lqcviw.ico"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\LQCViw.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Abrir o LQCViw"
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "PortugueseBR"

; Só o que o instalador criou: nunca apaga a pasta escolhida inteira, que pode ter outras coisas.
!macro Limpar
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\lib"
  RMDir /r "$INSTDIR\exemplos"
  RMDir /r "$INSTDIR\fontes"
  Delete "$INSTDIR\LQCViw.exe"
  Delete "$INSTDIR\lqcviw-cli.exe"
  Delete "$INSTDIR\lqcviw.py"
  Delete "$INSTDIR\lqcviw.ico"
  Delete "$INSTDIR\LICENCAS.md"
  Delete "$INSTDIR\LICENSE.txt"
!macroend

; Com o programa aberto, os arquivos em uso não podem ser trocados.
; O Windows deixa renomear um programa aberto, mas não abri-lo para escrita.
!macro Fechado ARQUIVO
  !define /redef TENTAR ${__COUNTER__}
  tentar${TENTAR}:
  ${If} ${FileExists} "$INSTDIR\python\${ARQUIVO}"
    ClearErrors
    FileOpen $0 "$INSTDIR\python\${ARQUIVO}" a
    ${If} ${Errors}
      MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "O LQCViw está aberto. Feche-o para continuar." /SD IDCANCEL IDRETRY tentar${TENTAR}
      SetErrorLevel 2
      Quit
    ${EndIf}
    FileClose $0
  ${EndIf}
!macroend

!macro Tipo EXT ID NOME
  WriteRegStr HKCU "Software\Classes\${ID}" "" "${NOME}"
  WriteRegStr HKCU "Software\Classes\${ID}\DefaultIcon" "" "$INSTDIR\lqcviw.ico"
  WriteRegStr HKCU "Software\Classes\${ID}\shell\open\command" "" '"$INSTDIR\LQCViw.exe" "%1"'
  WriteRegStr HKCU "Software\Classes\${EXT}" "" "${ID}"
!macroend
!macro Oferecer EXT
  WriteRegStr HKCU "Software\Classes\${EXT}\OpenWithProgids" "LQCViw.Arquivo" ""
!macroend
!macro Esquecer EXT
  DeleteRegValue HKCU "Software\Classes\${EXT}\OpenWithProgids" "LQCViw.Arquivo"
!macroend
!macro Todos ACAO
  !insertmacro ${ACAO} ".xyz"
  !insertmacro ${ACAO} ".molden"
  !insertmacro ${ACAO} ".cube"
  !insertmacro ${ACAO} ".cub"
  !insertmacro ${ACAO} ".fchk"
  !insertmacro ${ACAO} ".hess"
  !insertmacro ${ACAO} ".cif"
  !insertmacro ${ACAO} ".pdb"
  !insertmacro ${ACAO} ".mol"
  !insertmacro ${ACAO} ".sdf"
  !insertmacro ${ACAO} ".out"
  !insertmacro ${ACAO} ".log"
!macroend

Function .onInit
  ${IfNot} ${RunningX64}
  ${OrIfNot} ${AtLeastWin10}
    MessageBox MB_ICONSTOP "O LQCViw precisa do Windows 10 ou 11 de 64 bits." /SD IDOK
    SetErrorLevel 3
    Abort
  ${EndIf}
FunctionEnd

Section
  !insertmacro Fechado "pythonw.exe"
  !insertmacro Fechado "python.exe"
  DetailPrint "Retirando a versão anterior"
  !insertmacro Limpar
  SetOutPath "$INSTDIR"
  ClearErrors
  File /r "${ORIGEM}/*"
  ${If} ${Errors}
    MessageBox MB_ICONSTOP "Nem todos os arquivos foram gravados. Verifique o espaço em disco e instale de novo." /SD IDOK
    SetErrorLevel 4
    Quit
  ${EndIf}
  WriteUninstaller "$INSTDIR\desinstalar.exe"
  CreateShortcut "$SMPROGRAMS\LQCViw.lnk" "$INSTDIR\LQCViw.exe" "" "$INSTDIR\lqcviw.ico"
  CreateShortcut "$DESKTOP\LQCViw.lnk" "$INSTDIR\LQCViw.exe" "" "$INSTDIR\lqcviw.ico"
  !insertmacro Tipo ".lqcproj" "LQCViw.Projeto" "Projeto do LQCViw"
  !insertmacro Tipo ".lqcconj" "LQCViw.Conjunto" "Conjunto de arquivos do LQCViw"
  !insertmacro Tipo ".lqcres" "LQCViw.Resultado" "Resultado do LQCViw"
  !insertmacro Tipo ".adts" "LQCViw.ADTS" "Busca de selas do ADTS"
  WriteRegStr HKCU "Software\Classes\LQCViw.Arquivo\DefaultIcon" "" "$INSTDIR\lqcviw.ico"
  WriteRegStr HKCU "Software\Classes\LQCViw.Arquivo\shell\open\command" "" '"$INSTDIR\LQCViw.exe" "%1"'
  WriteRegStr HKCU "Software\Classes\LQCViw.Arquivo\Application" "ApplicationName" "LQCViw"
  !insertmacro Todos Oferecer
  WriteRegStr HKCU "Software\LQC\LQCViw-instalador" "Pasta" "$INSTDIR"
  WriteRegStr HKCU "${DESINSTALAR}" "DisplayName" "LQCViw"
  WriteRegStr HKCU "${DESINSTALAR}" "DisplayVersion" "${VERSAO}"
  WriteRegStr HKCU "${DESINSTALAR}" "Publisher" "Laboratório de Química Computacional"
  WriteRegStr HKCU "${DESINSTALAR}" "DisplayIcon" "$INSTDIR\lqcviw.ico"
  WriteRegStr HKCU "${DESINSTALAR}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${DESINSTALAR}" "UninstallString" '"$INSTDIR\desinstalar.exe"'
  WriteRegStr HKCU "${DESINSTALAR}" "QuietUninstallString" '"$INSTDIR\desinstalar.exe" /S'
  WriteRegDWORD HKCU "${DESINSTALAR}" "NoModify" 1
  WriteRegDWORD HKCU "${DESINSTALAR}" "NoRepair" 1
  WriteRegDWORD HKCU "${DESINSTALAR}" "EstimatedSize" ${TAMANHO}
  ${RefreshShellIcons}
SectionEnd

Section Uninstall
  !insertmacro Fechado "pythonw.exe"
  !insertmacro Fechado "python.exe"
  !insertmacro Limpar
  Delete "$INSTDIR\desinstalar.exe"
  RMDir "$INSTDIR"
  Delete "$SMPROGRAMS\LQCViw.lnk"
  Delete "$DESKTOP\LQCViw.lnk"
  DeleteRegKey HKCU "Software\Classes\LQCViw.Projeto"
  DeleteRegKey HKCU "Software\Classes\LQCViw.Conjunto"
  DeleteRegKey HKCU "Software\Classes\LQCViw.Resultado"
  DeleteRegKey HKCU "Software\Classes\LQCViw.ADTS"
  DeleteRegKey HKCU "Software\Classes\LQCViw.Arquivo"
  DeleteRegKey HKCU "Software\Classes\.lqcproj"
  DeleteRegKey HKCU "Software\Classes\.lqcconj"
  DeleteRegKey HKCU "Software\Classes\.lqcres"
  DeleteRegKey HKCU "Software\Classes\.adts"
  !insertmacro Todos Esquecer
  DeleteRegKey HKCU "${DESINSTALAR}"
  DeleteRegKey HKCU "Software\LQC\LQCViw-instalador"
  ${RefreshShellIcons}
SectionEnd
