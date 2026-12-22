param([string]$Path = "$PSScriptRoot\test.png")
$b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($Path))
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post `
  -ContentType "application/json" -Body (@{image=$b64} | ConvertTo-Json)