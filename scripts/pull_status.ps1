$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$hpcAccount = 'hyan904@hpc2login.hpc.hkust-gz.edu.cn'
$remoteRoot = '/hpc2hdd/home/hyan904/project/Project_4'
$statusText = & ssh -o BatchMode=yes $hpcAccount "cd $remoteRoot && envs/part1/bin/python scripts/status.py"
if ($LASTEXITCODE -ne 0) { throw 'HPC status query failed.' }
$logRoot = Join-Path $projectRoot 'logs'
[IO.Directory]::CreateDirectory($logRoot) | Out-Null
[IO.File]::WriteAllText((Join-Path $logRoot 'HPC_STATUS.json'), ($statusText -join "`n") + "`n", [Text.UTF8Encoding]::new($false))
& scp -o BatchMode=yes "${hpcAccount}:${remoteRoot}/docs/PART1_RESULTS.zh-CN.md" (Join-Path $projectRoot 'docs\PART1_RESULTS.zh-CN.md')
if ($LASTEXITCODE -ne 0) { throw 'Result report download failed.' }
Write-Host 'Updated logs/HPC_STATUS.json and docs/PART1_RESULTS.zh-CN.md.'
