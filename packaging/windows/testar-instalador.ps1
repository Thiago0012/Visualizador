# Testa o instalador em uma máquina Windows descartável. Uso: testar-instalador.ps1 instalar | antivirus | usar | nucleo | motores | interface-1…4
param([string]$parte)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$base = "$env:LOCALAPPDATA\Programas do João\LQCViw"          # espaço e acento, como em muitos computadores brasileiros
$exe = (Resolve-Path dist\LQCViw-*-windows.exe).Path
$py = "$base\python\python.exe"
$reg = "$PWD\registros"
New-Item -ItemType Directory -Force $reg | Out-Null

function Instalar {
  $p = Start-Process $exe -ArgumentList "/S /D=$base" -Wait -PassThru
  if ($p.ExitCode -or -not (Test-Path "$base\LQCViw.exe")) { throw "instalação falhou: $($p.ExitCode)" }
}
function Conferir($texto) { if ($LASTEXITCODE) { throw "$texto terminou com código $LASTEXITCODE" } else { "ok: $texto" } }

function Foto($arquivo) {
  Add-Type -AssemblyName System.Windows.Forms, System.Drawing
  $t = [Windows.Forms.Screen]::PrimaryScreen.Bounds
  $b = New-Object Drawing.Bitmap $t.Width, $t.Height
  [Drawing.Graphics]::FromImage($b).CopyFromScreen($t.Location, [Drawing.Point]::Empty, $t.Size)
  $b.Save($arquivo)
}

switch -Regex ($parte) {
  '^instalar$' {
    $t = Measure-Command { Instalar }
    "Instalado em $([int]$t.TotalSeconds) s: $([int]((Get-ChildItem $base -Recurse -File | Measure-Object Length -Sum).Sum / 1MB)) MB"
  }
  '^antivirus$' {
    $mp = "$env:ProgramFiles\Windows Defender\MpCmdRun.exe"
    & $mp -SignatureUpdate | Select-Object -Last 2
    Get-MpComputerStatus | Format-List AMServiceEnabled, AntivirusSignatureVersion, AntivirusSignatureLastUpdated
    foreach ($alvo in $exe, $base) {
      & $mp -Scan -ScanType 3 -File $alvo -DisableRemediation | Tee-Object "$reg\antivirus.txt" -Append
      Conferir "antivírus em $(Split-Path $alvo -Leaf)"
    }
    # Só no perfil de quem instalou: nada em pastas do sistema nem iniciado com o Windows.
    if (Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run' -ErrorAction SilentlyContinue | Where-Object { "$_" -match 'LQCViw' }) { throw 'o programa inicia com o Windows' }
    if (Test-Path "$env:ProgramFiles\LQCViw") { throw 'arquivos em pasta do sistema' }
  }
  '^usar$' {
    $cli = "$base\lqcviw-cli.exe"
    & $cli --version; Conferir 'versão'
    & $cli diagnostico; Conferir 'diagnóstico'
    & $cli info "$base\exemplos\programas\orca\dvb_ir.out.gz" "$base\exemplos\formaldeido_b3lyp\resultado.lqcres"; Conferir 'info'
    & $cli info --juntos "$base\exemplos\hcn_hnc"; Conferir 'info --juntos'
    & $py -I -X utf8 -W ignore "$PWD\packaging\resumo.py" $base "$PWD\packaging\resumo-exemplos.txt" > "$reg\resumo-windows.txt"; $r = $LASTEXITCODE
    Get-Content "$reg\resumo-windows.txt" -Encoding utf8 | Select-String -Context 0, 2 'DIFERENTE|^Comparação'; $global:LASTEXITCODE = $r; Conferir 'resumo dos exemplos'
    New-Item -ItemType Directory -Force "$reg\saída" | Out-Null
    Push-Location "$reg\saída"
    & $cli converter "$base\exemplos\formaldeido_b3lyp\resultado.lqcres" "geometria final.mol"; Conferir 'converter'
    $env:LQCVIW_BASE = $base
    foreach ($modo in 'programa', 'sistema') {          # desenho pelo processador e o que o Windows escolher
      if ($modo -eq 'programa') { $env:QT_OPENGL = 'software' } else { $env:QT_OPENGL = $null }
      & $py -I -X utf8 -W ignore "$PWD\..\..\packaging\fumaca.py" $(if ($modo -eq 'sistema') { 'modelos' }) 2>&1 | Tee-Object "$reg\fumaca-$modo.txt"
      Conferir "janela instalada ($modo)"
    }
    Pop-Location
    # Como quem usa: dois cliques em um arquivo.
    Copy-Item "$base\exemplos\hcn_hnc\irc\resultado.lqcres" "$reg\reação.lqcres"
    Start-Process "$reg\reação.lqcres"
    $w = $null
    foreach ($i in 1..60) { Start-Sleep 1; $w = Get-Process pythonw -ErrorAction SilentlyContinue | Where-Object MainWindowTitle; if ($w) { break } }
    if (-not $w) { Foto "$reg\sem-janela.png"; throw 'a janela não abriu pelo arquivo' }
    # O Qt troca a janela do sistema ao criar o visualizador 3D, e o PowerShell guarda a primeira que viu: o Refresh busca a atual.
    foreach ($i in 1..60) { Start-Sleep 1; $w.Refresh(); if ($w.MainWindowTitle -like '*lqcres*') { break } }
    Start-Sleep 5; $w.Refresh()
    Foto "$reg\tela.png"
    if ($w.MainWindowTitle -notlike '*lqcres*') { throw "o arquivo não abriu: $($w.MainWindowTitle)" }
    $rede = Get-NetTCPConnection -OwningProcess $w.Id -ErrorAction SilentlyContinue
    if ($rede) { $rede | Format-Table; throw 'o programa abriu conexões de rede' } else { 'Nenhuma conexão de rede.' }
    "Janela: $($w.MainWindowTitle)"
    # Com o programa aberto, a atualização para e não estraga nada.
    $p = Start-Process $exe -ArgumentList "/S /D=$base" -Wait -PassThru
    if ($p.ExitCode -ne 2) { throw "a atualização devia recusar com o programa aberto: $($p.ExitCode)" }
    $w.CloseMainWindow() | Out-Null
    if (-not $w.WaitForExit(20000)) { Foto "$reg\nao-fechou.png"; $w.Kill(); throw 'a janela não fechou' }
    Get-Content "$env:LOCALAPPDATA\LQCViw\lqcviw.log" -ErrorAction SilentlyContinue | Tee-Object "$reg\lqcviw.log"
    Set-Content "$base\meu arquivo.txt" 'de quem usa'
    Instalar
    & $cli --version; Conferir 'atualização por cima'
    Start-Process "$base\desinstalar.exe" -ArgumentList "/S _?=$base" -Wait
    $resto = (Get-ChildItem $base -Name) -join ', '
    if ((Test-Path "$base\lib") -or (Test-Path "$base\python") -or -not (Test-Path "$base\meu arquivo.txt")) { throw "desinstalação: sobrou $resto" }
    if (Test-Path 'HKCU:\Software\Classes\.lqcproj') { throw 'desinstalação: sobrou o registro' }
    'Instalador aprovado.'
  }
  '^(nucleo|motores|interface-\d)$' {
    pipx install uv==0.14.0
    uv pip install -q --python $py --target "$PWD\extra" 'pytest>=8' pytest-timeout
    $env:PYTHONPATH = "$PWD\src;$base\lib;$PWD\extra"
    $env:PYTHONUTF8 = '1'; $env:QT_OPENGL = 'software'; $env:QT_QPA_PLATFORM = 'windows'
    $env:LQCVIW_PROGRAMAS = "$base\python\Library\bin"; $env:LQCVIW_FONTES = "$base\fontes"
    $a = 'edicao or medidas or matriz or teoria or largura or idioma or recuperacao or sela or setas or esquemas or camera or trajetoria or abrir or varios'
    $q = switch ($parte) {
      'nucleo' { , @('tests', '--ignore=tests/test_interface.py', '--ignore=tests/test_motores.py') }
      'motores' { , @('tests/test_motores.py') }
      'interface-1' { , @('tests/test_interface.py', '-k', 'menus') }
      'interface-2' { , @('tests/test_interface.py', '-k', $a) }
      'interface-3' { , @('tests/test_interface.py', '-k', 'paineis and not (menus or largura)') }
      'interface-4' { , @('tests/test_interface.py', '-k', "not (menus or paineis or $a)") }
    }
    & $py -m pytest -q --tb=short --timeout=900 -p no:cacheprovider @q 2>&1 | Tee-Object "$reg\$parte.txt"
    Conferir $parte
  }
}
