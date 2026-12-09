# instalar_windows.ps1 — RoboTech en una laptop con Windows 10/11 sin nada.
# Clic derecho > "Ejecutar con PowerShell" (o en PowerShell como administrador):
#   powershell -ExecutionPolicy Bypass -File instalar_windows.ps1
#
# 1ª vez: instala WSL + Ubuntu 22.04 y pide reiniciar.
# Después de reiniciar (y crear tu usuario de Ubuntu), córrelo otra vez:
#   descarga y ejecuta instalar_todo.sh dentro de Ubuntu.

$ErrorActionPreference = "Stop"
$Distro = "Ubuntu-22.04"
$Url = "https://raw.githubusercontent.com/J517-MAKER/robotech-sim2d-fork-juan/main/scripts/instalar_todo.sh"

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
         ).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    Write-Host "Reabriendo como administrador..." -ForegroundColor Yellow
    Start-Process powershell "-ExecutionPolicy Bypass -File `"$PSCommandPath`"" -Verb RunAs
    exit
}

$tieneWsl = $false
try { wsl --status *> $null; if ($LASTEXITCODE -eq 0) { $tieneWsl = $true } } catch {}
$distros = ""
if ($tieneWsl) { $distros = (wsl -l -q) -join " " -replace "`0", "" }

if (-not $tieneWsl -or $distros -notmatch "Ubuntu") {
    Write-Host "== Instalando WSL y $Distro (descarga ~1 GB) ==" -ForegroundColor Cyan
    wsl --install -d $Distro
    Write-Host ""
    Write-Host "LISTO EL PASO 1." -ForegroundColor Green
    Write-Host "1) Reinicia la computadora."
    Write-Host "2) Se abrira Ubuntu: crea tu usuario y contrasena (anotala)."
    Write-Host "3) Vuelve a correr este mismo archivo para instalar RoboTech."
    Read-Host "Enter para salir"
    exit
}

$d = ($distros -split "\s+" | Where-Object { $_ -match "Ubuntu" } | Select-Object -First 1)
Write-Host "== Instalando RoboTech dentro de $d (20-40 min) ==" -ForegroundColor Cyan
Write-Host "Te pedira la contrasena de tu usuario de Ubuntu."
wsl -d $d -- bash -lc "curl -fsSL $Url -o /tmp/instalar_todo.sh && bash /tmp/instalar_todo.sh"
Write-Host ""
Write-Host "Para usarlo: abre 'Ubuntu' desde el menu Inicio y escribe:  robotech" -ForegroundColor Green
Read-Host "Enter para salir"
