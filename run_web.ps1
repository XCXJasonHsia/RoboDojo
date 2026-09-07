param(
    [ValidateSet('auto', 'ros2', 'gemini', 'orbbec', 'opencv')]
    [string]$SourceMode = 'ros2',
    [int]$Port = 8080,
    [int]$ImageSize = 640
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
$appPath = Join-Path $projectRoot 'gemini2_yolo_lab.py'

if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw "没有找到项目虚拟环境：$pythonPath。请先运行 .\setup_windows.ps1"
}

Set-Location $projectRoot
& $pythonPath $appPath --source $SourceMode --ros2-bridge-url 'http://127.0.0.1:8765' --imgsz $ImageSize --grid-rows 1 --grid-cols 3 --port $Port
