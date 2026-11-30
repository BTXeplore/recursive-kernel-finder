param(
    [Parameter(Mandatory)]
    [ValidateSet('start', 'stop', 'status')]
    [string]$Action
)

$ErrorActionPreference = 'Stop'
$container = 'codex-sglang-local'
$endpoint = 'http://127.0.0.1:30000'
$image = 'sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f'

$dockerVersion = docker info --format '{{.ServerVersion}}' 2>$null
if ($LASTEXITCODE -ne 0) {
    throw 'Start Docker Desktop and wait for the Linux engine to become ready.'
}

$name = docker ps -a --filter "name=^/$container$" --format '{{.Names}}'
if ($LASTEXITCODE -ne 0) { throw 'Docker could not list local containers.' }
$exists = $name -eq $container
if ($exists) {
    $labels = docker inspect $container --format '{{json .Config.Labels}}' | ConvertFrom-Json
    if ($labels.'codex.scope' -ne 'local-sglang') {
        throw "The name $container is already used by another service."
    }
}

switch ($Action) {
    'status' {
        if ($exists) {
            docker inspect $container --format '{{.State.Status}}'
            Write-Output "$endpoint/v1"
        } else {
            Write-Output 'Container has not been created.'
        }
    }
    'stop' {
        if ($exists) {
            docker stop $container
            if ($LASTEXITCODE -ne 0) { throw 'Docker could not stop SGLang.' }
        }
    }
    'start' {
        if ($exists) {
            docker start $container | Out-Null
        } else {
            $model = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'model')).Path
            if (!(Test-Path -LiteralPath (Join-Path $model 'model.safetensors'))) {
                throw 'The model weight is missing from the model folder.'
            }
            docker run -d --name $container --label codex.scope=local-sglang --gpus all `
                --shm-size 1g --publish 127.0.0.1:30000:30000 `
                --mount "type=bind,src=$model,dst=/model,readonly" `
                --env HF_HUB_OFFLINE=1 --entrypoint python3 $image `
                -m sglang.launch_server --model-path /model --served-model-name qwen2.5-1.5b-local `
                --host 0.0.0.0 --port 30000 --context-length 4096 --max-total-tokens 4096 `
                --max-running-requests 2 --chunked-prefill-size 512 --mem-fraction-static 0.82 `
                --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled `
                --dtype float16 --attention-backend triton --sampling-backend pytorch | Out-Null
        }
        if ($LASTEXITCODE -ne 0) { throw 'Docker could not start SGLang.' }
        $deadline = (Get-Date).AddMinutes(6)
        do {
            try {
                $null = Invoke-WebRequest -UseBasicParsing -Uri "$endpoint/health" -TimeoutSec 2
                Write-Output "$endpoint/v1"
                exit 0
            } catch {
                if ((docker inspect $container --format '{{.State.Running}}') -ne 'true') {
                    docker logs --tail 30 $container
                    throw 'SGLang exited during initialization.'
                }
                Start-Sleep -Seconds 2
            }
        } while ((Get-Date) -lt $deadline)
        throw 'SGLang has not answered its health check. Check docker logs codex-sglang-local.'
    }
}
