# Script para configurar CUDA 12.1 y PyTorch con soporte CUDA
# Ejecutar este script DESPUES de instalar CUDA 12.1

Write-Host "=== Configuracion de CUDA 12.1 para Mamba-SSM ===" -ForegroundColor Cyan

# Ruta tipica de CUDA 12.1 (ajusta si instalaste en otra ubicacion)
$CUDA_12_1_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1"

# Verificar si CUDA 12.1 esta instalado
if (Test-Path $CUDA_12_1_PATH) {
    Write-Host "[OK] CUDA 12.1 encontrado en: $CUDA_12_1_PATH" -ForegroundColor Green
    
    # Configurar variables de entorno para esta sesion
    $env:CUDA_HOME = $CUDA_12_1_PATH
    $env:CUDA_PATH = $CUDA_12_1_PATH
    $binPath = Join-Path $CUDA_12_1_PATH "bin"
    $libnvvpPath = Join-Path $CUDA_12_1_PATH "libnvvp"
    $env:PATH = "$binPath;$libnvvpPath;$env:PATH"
    
    Write-Host "[OK] Variables de entorno configuradas para esta sesion" -ForegroundColor Green
    
    # Verificar nvcc
    Write-Host "`nVerificando nvcc..." -ForegroundColor Yellow
    $nvccVersion = & nvcc --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host $nvccVersion -ForegroundColor Green
    } else {
        Write-Host "[ADVERTENCIA] nvcc no se encontro en PATH" -ForegroundColor Yellow
    }
    
    Write-Host "`n=== Instrucciones para configurar permanentemente ===" -ForegroundColor Cyan
    Write-Host "1. Presiona Win + R, escribe 'sysdm.cpl' y presiona Enter" -ForegroundColor White
    Write-Host "2. Ve a 'Opciones avanzadas' > 'Variables de entorno'" -ForegroundColor White
    Write-Host "3. En 'Variables del sistema', crea o edita:" -ForegroundColor White
    Write-Host "   - CUDA_HOME = $CUDA_12_1_PATH" -ForegroundColor Yellow
    Write-Host "   - CUDA_PATH = $CUDA_12_1_PATH" -ForegroundColor Yellow
    Write-Host "4. Edita 'Path' y anade:" -ForegroundColor White
    $binPathDisplay = Join-Path $CUDA_12_1_PATH "bin"
    $libnvvpPathDisplay = Join-Path $CUDA_12_1_PATH "libnvvp"
    Write-Host "   - $binPathDisplay" -ForegroundColor Yellow
    Write-Host "   - $libnvvpPathDisplay" -ForegroundColor Yellow
    Write-Host "5. Reinicia PowerShell despues de hacer los cambios" -ForegroundColor White
    
} else {
    Write-Host "[ERROR] CUDA 12.1 no encontrado en la ruta esperada" -ForegroundColor Red
    Write-Host "Por favor, instala CUDA 12.1 primero desde:" -ForegroundColor Yellow
    Write-Host "https://developer.nvidia.com/cuda-12-1-0-download-archive" -ForegroundColor Cyan
    Write-Host "`nSi instalaste CUDA 12.1 en otra ubicacion, edita este script" -ForegroundColor Yellow
    Write-Host "y cambia la variable `$CUDA_12_1_PATH" -ForegroundColor Yellow
}

Write-Host "`n=== Comandos para instalar PyTorch con CUDA 12.1 ===" -ForegroundColor Cyan
Write-Host "Activa tu entorno virtual y ejecuta:" -ForegroundColor White
Write-Host "pip uninstall torch torchvision torchaudio" -ForegroundColor Yellow
Write-Host "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121" -ForegroundColor Yellow
Write-Host "pip install mamba-ssm" -ForegroundColor Yellow

