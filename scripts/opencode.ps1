# Keep CLI-generated state inside the project. No global installation is required.
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:XDG_DATA_HOME = Join-Path $projectRoot '.cache/opencode/data'
$env:XDG_CACHE_HOME = Join-Path $projectRoot '.cache/opencode/cache'
$env:XDG_CONFIG_HOME = Join-Path $projectRoot '.cache/opencode/config'
& (Join-Path $projectRoot '.tools/opencode/node_modules/.bin/opencode.cmd') @args
exit $LASTEXITCODE
