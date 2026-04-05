param(
    [Parameter(Mandatory = $true)]
    [string]$ImagePath,

    [string]$ModelPath = "notebooks\models\mobilenet_best.h5",

    [ValidateSet("cnn", "mobilenet")]
    [string]$ModelType = "",

    [switch]$Show
)

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

. .\activate.ps1

$cmd = @("-m", "src.predict", "--model", $ModelPath, "--image", $ImagePath)
if ($ModelType -ne "") {
    $cmd += @("--model_type", $ModelType)
}
if ($Show.IsPresent) {
    $cmd += "--show"
}

python @cmd
