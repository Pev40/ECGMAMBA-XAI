# Script de instalacion completa para Mamba-SSM con CUDA
# Ejecutar este script DESPUES de instalar CUDA 12.1 y configurar variables de entorno

Write-Host "=== Instalacion de Mamba-SSM con soporte CUDA ===" -ForegroundColor Cyan

# Verificar que estamos en el entorno virtual
if (-not $env:VIRTUAL_ENV) {
    Write-Host "[ADVERTENCIA] No se detecto un entorno virtual activo" -ForegroundColor Yellow
    Write-Host "Por favor, activa tu entorno virtual primero:" -ForegroundColor White
    Write-Host "  .\venv\Scripts\activate" -ForegroundColor Yellow
    exit 1
}

Write-Host "[OK] Entorno virtual detectado: $env:VIRTUAL_ENV" -ForegroundColor Green

# Configurar CUDA_HOME si no esta configurado
$CUDA_12_1_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1"
if (-not $env:CUDA_HOME) {
    if (Test-Path $CUDA_12_1_PATH) {
        Write-Host "[INFO] Configurando CUDA_HOME..." -ForegroundColor Yellow
        $env:CUDA_HOME = $CUDA_12_1_PATH
        $env:CUDA_PATH = $CUDA_12_1_PATH
        $binPath = Join-Path $CUDA_12_1_PATH "bin"
        $libnvvpPath = Join-Path $CUDA_12_1_PATH "libnvvp"
        $libPath = Join-Path $CUDA_12_1_PATH "lib\x64"
        $includePath = Join-Path $CUDA_12_1_PATH "include"
        $env:PATH = "$binPath;$libnvvpPath;$env:PATH"
        $env:CUDA_BIN_PATH = $binPath
        $env:CUDA_LIB_PATH = $libPath
        $env:CUDA_INCLUDE_PATH = $includePath
        Write-Host "[OK] CUDA_HOME configurado: $env:CUDA_HOME" -ForegroundColor Green
    } else {
        Write-Host "[ADVERTENCIA] CUDA_HOME no esta configurado y no se encontro CUDA 12.1" -ForegroundColor Yellow
        Write-Host "Ejecuta primero: .\setup_cuda.ps1" -ForegroundColor White
    }
} else {
    Write-Host "[OK] CUDA_HOME configurado: $env:CUDA_HOME" -ForegroundColor Green
    # Asegurar que todas las variables CUDA esten configuradas
    if ($env:CUDA_HOME) {
        $binPath = Join-Path $env:CUDA_HOME "bin"
        $libPath = Join-Path $env:CUDA_HOME "lib\x64"
        $includePath = Join-Path $env:CUDA_HOME "include"
        $env:CUDA_BIN_PATH = $binPath
        $env:CUDA_LIB_PATH = $libPath
        $env:CUDA_INCLUDE_PATH = $includePath
        if ($env:PATH -notlike "*$binPath*") {
            $env:PATH = "$binPath;$env:PATH"
        }
    }
}

# Verificar nvcc
Write-Host "`nVerificando nvcc..." -ForegroundColor Yellow
$nvccCheck = & nvcc --version 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host $nvccCheck -ForegroundColor Green
} else {
    Write-Host "[ERROR] nvcc no encontrado. Verifica la instalacion de CUDA 12.1" -ForegroundColor Red
    Write-Host "Intenta ejecutar primero: .\setup_cuda.ps1" -ForegroundColor Yellow
    exit 1
}

# Actualizar pip y setuptools
Write-Host "`n=== Actualizando pip y setuptools ===" -ForegroundColor Cyan
python -m pip install --upgrade pip setuptools wheel ninja packaging

# Limpiar instalaciones corruptas de PyTorch
Write-Host "`n=== Limpiando instalaciones corruptas ===" -ForegroundColor Cyan
$sitePackages = Join-Path $env:VIRTUAL_ENV "Lib\site-packages"
$corruptDirs = Get-ChildItem -Path $sitePackages -Directory -Filter "*orch*" -ErrorAction SilentlyContinue | Where-Object {
    $_.Name -match "^[^t]*orch" -or $_.Name -match "torch[^a-z]"
}
if ($corruptDirs) {
    Write-Host "Encontradas instalaciones corruptas, limpiando..." -ForegroundColor Yellow
    foreach ($dir in $corruptDirs) {
        Write-Host "  Eliminando: $($dir.Name)" -ForegroundColor Yellow
        Remove-Item -Path $dir.FullName -Recurse -Force -ErrorAction SilentlyContinue
    }
    # Tambien buscar archivos .dist-info corruptos
    $corruptInfo = Get-ChildItem -Path $sitePackages -Filter "*orch*.dist-info" -ErrorAction SilentlyContinue | Where-Object {
        $_.Name -match "^[^t]*orch"
    }
    foreach ($info in $corruptInfo) {
        Write-Host "  Eliminando: $($info.Name)" -ForegroundColor Yellow
        Remove-Item -Path $info.FullName -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# Desinstalar PyTorch si esta instalado (limpieza completa)
Write-Host "`n=== Desinstalando PyTorch existente ===" -ForegroundColor Cyan
pip uninstall -y torch torchvision torchaudio

# Instalar numpy primero (necesario para la compilacion de causal-conv1d y mamba-ssm)
Write-Host "`n=== Instalando numpy (requerido para compilacion) ===" -ForegroundColor Cyan
pip install numpy

# Instalar PyTorch con CUDA 12.1
Write-Host "`n=== Instalando PyTorch con CUDA 12.1 ===" -ForegroundColor Cyan
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Verificar instalacion de PyTorch
Write-Host "`n=== Verificando instalacion de PyTorch ===" -ForegroundColor Cyan
$pytorchVerifyScript = @"
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA disponible: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'Num GPUs: {torch.cuda.device_count()}')
    print('CUDA_AVAILABLE=True')
else:
    print('CUDA_AVAILABLE=False')
    if '+cpu' in torch.__version__:
        print('ERROR: PyTorch CPU-only instalado en lugar de CUDA')
"@
$pytorchVerifyScript | Out-File -FilePath "$env:TEMP\verify_pytorch.py" -Encoding utf8
python "$env:TEMP\verify_pytorch.py"
$pytorchCheck = python "$env:TEMP\verify_pytorch.py" 2>&1
Remove-Item "$env:TEMP\verify_pytorch.py" -ErrorAction SilentlyContinue

if ($pytorchCheck -match "CUDA_AVAILABLE=False" -or $pytorchCheck -match "PyTorch CPU-only") {
    Write-Host "[ERROR] PyTorch no detecta CUDA o se instalo la version CPU-only" -ForegroundColor Red
    Write-Host "Por favor:" -ForegroundColor Yellow
    Write-Host "1. Verifica que CUDA 12.1 este correctamente instalado" -ForegroundColor Yellow
    Write-Host "2. Ejecuta primero: .\setup_cuda.ps1" -ForegroundColor Yellow
    Write-Host "3. Asegurate de que las variables de entorno CUDA esten configuradas" -ForegroundColor Yellow
    Write-Host "4. Re-ejecuta este script" -ForegroundColor Yellow
    Write-Host "`nContinuando de todas formas, pero causal-conv1d y mamba-ssm pueden fallar..." -ForegroundColor Yellow
} else {
    Write-Host "[OK] PyTorch con CUDA instalado correctamente" -ForegroundColor Green
}

# Instalar dependencias base restantes
Write-Host "`n=== Instalando dependencias base ===" -ForegroundColor Cyan
pip install scipy wfdb tqdm tensorboard

# Verificar compilador C++ de Visual Studio
Write-Host "`n=== Verificando compilador C++ ===" -ForegroundColor Cyan

# Verificar redistribuibles de Visual Studio (necesarias para ejecutar código compilado)
Write-Host "[INFO] Verificando redistribuibles de Visual Studio..." -ForegroundColor Cyan
$redistPaths = @(
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Redist\MSVC",
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\Community\VC\Redist\MSVC"
)
$redistFound = $false
foreach ($redistPath in $redistPaths) {
    if (Test-Path $redistPath) {
        $redistVersions = Get-ChildItem -Path $redistPath -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -match "^\d+\.\d+" }
        if ($redistVersions) {
            Write-Host "[OK] Redistribuibles encontradas en: $redistPath" -ForegroundColor Green
            foreach ($version in $redistVersions) {
                Write-Host "     - Versión: $($version.Name)" -ForegroundColor Cyan
            }
            $redistFound = $true
            break
        }
    }
}
if (-not $redistFound) {
    Write-Host "[ADVERTENCIA] No se encontraron redistribuibles de Visual Studio" -ForegroundColor Yellow
    Write-Host "[INFO] Pueden ser necesarias para ejecutar código compilado" -ForegroundColor Yellow
}

$clPath = Get-Command cl.exe -ErrorAction SilentlyContinue
$vsPaths = @(
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat",
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat",
    "C:\Program Files\Microsoft Visual Studio\2024\Community\VC\Auxiliary\Build\vcvarsall.bat",
    "C:\Program Files\Microsoft Visual Studio\2024\BuildTools\VC\Auxiliary\Build\vcvarsall.bat"
)

# Detectar versión de Visual Studio y del compilador MSVC
$vsVersion = $null
$vsYear = $null
$msvcVersion = $null
$needsCudaWorkaround = $false

if ($clPath) {
    try {
        # Intentar detectar desde la ruta del compilador
        $clFullPath = (Get-Command cl.exe).Source
        Write-Host "[INFO] Ruta del compilador: $clFullPath" -ForegroundColor Cyan
        
        # Detectar año de VS desde la ruta
        if ($clFullPath -match "2024") {
            $vsYear = 2024
        } elseif ($clFullPath -match "2022") {
            $vsYear = 2022
        } elseif ($clFullPath -match "2019") {
            $vsYear = 2019
        } elseif ($clFullPath -match "2017") {
            $vsYear = 2017
        }
        
        # Detectar versión del compilador MSVC desde la ruta (ej: 14.44.35207)
        if ($clFullPath -match "MSVC\\(\d+)\.(\d+)\.(\d+)") {
            $msvcMajor = [int]$matches[1]
            $msvcMinor = [int]$matches[2]
            $msvcBuild = [int]$matches[3]
            $msvcVersion = "$msvcMajor.$msvcMinor.$msvcBuild"
            Write-Host "[INFO] Versión MSVC detectada: $msvcVersion" -ForegroundColor Cyan
            
            # CUDA 12.1 soporta oficialmente hasta MSVC 14.39 (VS 2022 inicial)
            # Versiones más nuevas (14.40+) pueden requerir workaround
            if ($msvcMajor -eq 14 -and $msvcMinor -ge 40) {
                $needsCudaWorkaround = $true
                Write-Host "[ADVERTENCIA] Versión MSVC $msvcVersion es muy nueva para CUDA 12.1" -ForegroundColor Yellow
                Write-Host "[INFO] Se aplicará workaround para permitir compilación" -ForegroundColor Yellow
            }
        }
        
        # También verificar desde la salida del compilador
        if (-not $msvcVersion) {
            $clOutput = & cl.exe 2>&1 | Out-String
            if ($clOutput -match "Version (\d+)\.(\d+)\.(\d+)") {
                $msvcVersion = "$($matches[1]).$($matches[2]).$($matches[3])"
                Write-Host "[INFO] Versión MSVC desde salida: $msvcVersion" -ForegroundColor Cyan
            }
        }
    } catch {
        Write-Host "[ADVERTENCIA] Error al detectar versión: $_" -ForegroundColor Yellow
    }
}

$hasCompiler = $false
if ($clPath) {
    Write-Host "[OK] Compilador C++ encontrado en PATH" -ForegroundColor Green
    if ($vsYear) {
        Write-Host "[INFO] Visual Studio $vsYear detectado" -ForegroundColor Green
    }
    if ($msvcVersion) {
        Write-Host "[INFO] Compilador MSVC versión: $msvcVersion" -ForegroundColor Green
    }
    if ($needsCudaWorkaround) {
        Write-Host "[ADVERTENCIA] Esta versión de MSVC puede requerir workaround para CUDA 12.1" -ForegroundColor Yellow
    }
    $env:DISTUTILS_USE_SDK = "1"
    $hasCompiler = $true
} else {
    foreach ($vsPath in $vsPaths) {
        if (Test-Path $vsPath) {
            Write-Host "[INFO] Visual Studio detectado en: $vsPath" -ForegroundColor Yellow
            Write-Host "Intentando configurar variables de entorno del compilador..." -ForegroundColor Yellow
            try {
                # Ejecutar vcvarsall.bat y capturar variables de entorno
                $tempFile = [System.IO.Path]::GetTempFileName()
                $cmd = "`"$vsPath`" x64 > `"$tempFile`" 2>&1 && set"
                $envBlock = & cmd /c $cmd
                Remove-Item $tempFile -ErrorAction SilentlyContinue
                
                foreach ($line in $envBlock) {
                    if ($line -match "^(.+?)=(.*)$") {
                        $name = $matches[1]
                        $value = $matches[2]
                        [Environment]::SetEnvironmentVariable($name, $value, "Process")
                    }
                }
                
                # Detectar versión de Visual Studio desde la ruta
                if ($vsPath -match "2024") {
                    $vsYear = 2024
                    Write-Host "[INFO] Visual Studio 2024 detectado" -ForegroundColor Yellow
                } elseif ($vsPath -match "2022") {
                    $vsYear = 2022
                    Write-Host "[INFO] Visual Studio 2022 detectado" -ForegroundColor Green
                } elseif ($vsPath -match "2019") {
                    $vsYear = 2019
                } elseif ($vsPath -match "2017") {
                    $vsYear = 2017
                }
                
                # Intentar detectar versión MSVC desde la ruta del compilador después de configurar
                if ($clPath) {
                    $clFullPath = (Get-Command cl.exe).Source
                    if ($clFullPath -match "MSVC\\(\d+)\.(\d+)\.(\d+)") {
                        $msvcMajor = [int]$matches[1]
                        $msvcMinor = [int]$matches[2]
                        $msvcBuild = [int]$matches[3]
                        $msvcVersion = "$msvcMajor.$msvcMinor.$msvcBuild"
                        Write-Host "[INFO] Versión MSVC: $msvcVersion" -ForegroundColor Cyan
                        if ($msvcMajor -eq 14 -and $msvcMinor -ge 40) {
                            $needsCudaWorkaround = $true
                            Write-Host "[ADVERTENCIA] MSVC $msvcVersion puede requerir workaround para CUDA 12.1" -ForegroundColor Yellow
                        }
                    }
                }
                
                # Configurar DISTUTILS_USE_SDK para evitar activaciones multiples
                $env:DISTUTILS_USE_SDK = "1"
                # Configurar estandar C++17 para soportar operadores alternativos como 'and'
                $env:_CL_ = "/std:c++17 /permissive-"
                $env:CXXFLAGS = "/std:c++17"
                # Permitir uso de keywords alternativos en MSVC
                $env:_ALLOW_KEYWORD_MACROS = "1"
                # Verificar si ahora tenemos cl.exe
                $clPath = Get-Command cl.exe -ErrorAction SilentlyContinue
                if ($clPath) {
                    Write-Host "[OK] Compilador C++ configurado correctamente" -ForegroundColor Green
                    Write-Host "[OK] DISTUTILS_USE_SDK configurado" -ForegroundColor Green
                    Write-Host "[OK] Estándar C++17 configurado" -ForegroundColor Green
                    $hasCompiler = $true
                    break
                }
            } catch {
                Write-Host "[ADVERTENCIA] No se pudo configurar el compilador: $_" -ForegroundColor Yellow
            }
        }
    }
    
    if (-not $hasCompiler) {
        Write-Host "[ADVERTENCIA] Compilador C++ no encontrado o no configurado" -ForegroundColor Yellow
        Write-Host "Los paquetes necesitaran compilarse desde el codigo fuente." -ForegroundColor Yellow
        Write-Host "Si la compilacion falla, necesitaras instalar Visual Studio Build Tools." -ForegroundColor Yellow
    } else {
        # Configurar estandar C++17 incluso si el compilador ya estaba en PATH
        $env:_CL_ = "/std:c++17 /permissive-"
        $env:CXXFLAGS = "/std:c++17"
        $env:_ALLOW_KEYWORD_MACROS = "1"
    }
}

# Configurar rutas de headers de C++ correctamente (para solucionar problemas con cstddef y crtdefs.h)
if ($clPath) {
    try {
        $clFullPath = (Get-Command cl.exe).Source
        Write-Host "[INFO] Compilador activo: $clFullPath" -ForegroundColor Cyan
        
        # Obtener la ruta base de MSVC (ej: C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.44.35207)
        $msvcBasePath = Split-Path (Split-Path (Split-Path $clFullPath)) -Parent
        $vcToolsPath = Split-Path (Split-Path $msvcBasePath) -Parent  # VC\Tools
        $vcPath = Split-Path $vcToolsPath -Parent  # VC
        
        # Rutas importantes de headers
        $includePath = Join-Path $msvcBasePath "include"
        $atlmfcInclude = Join-Path $msvcBasePath "atlmfc\include"
        $sharedInclude = Join-Path $vcPath "include"
        $umInclude = Join-Path $sharedInclude "um"
        $ucrtInclude = Join-Path $sharedInclude "ucrt"
        $sharedSource = Join-Path $vcPath "include"
        
        # Construir la variable INCLUDE con todas las rutas necesarias (en el orden correcto)
        $includePaths = @()
        
        # Orden importante: primero los headers específicos de la versión, luego los compartidos
        if (Test-Path $includePath) { 
            $includePaths += $includePath
            Write-Host "[INFO] MSVC Include: $includePath" -ForegroundColor Green
        }
        if (Test-Path $atlmfcInclude) { 
            $includePaths += $atlmfcInclude
        }
        if (Test-Path $sharedInclude) { 
            $includePaths += $sharedInclude
            Write-Host "[INFO] Shared Include: $sharedInclude" -ForegroundColor Green
        }
        if (Test-Path $umInclude) { 
            $includePaths += $umInclude
            Write-Host "[INFO] Windows SDK UM: $umInclude" -ForegroundColor Green
        }
        if (Test-Path $ucrtInclude) { 
            $includePaths += $ucrtInclude
            Write-Host "[INFO] UCRT Include: $ucrtInclude" -ForegroundColor Green
        }
        
        # Buscar Windows SDK (puede estar en diferentes ubicaciones)
        $windowsSdkPaths = @(
            "${env:ProgramFiles(x86)}\Windows Kits\10\Include",
            "$env:ProgramFiles\Windows Kits\10\Include"
        )
        
        $windowsSdkVersion = $null
        foreach ($sdkPath in $windowsSdkPaths) {
            if (Test-Path $sdkPath) {
                # Buscar la versión más reciente del SDK
                $sdkVersions = Get-ChildItem -Path $sdkPath -Directory -ErrorAction SilentlyContinue | 
                    Where-Object { $_.Name -match "^\d+\.\d+" } | 
                    Sort-Object { [Version]$_.Name } -Descending
                
                if ($sdkVersions) {
                    $windowsSdkVersion = $sdkVersions[0].Name
                    $sdkInclude = Join-Path $sdkPath $windowsSdkVersion
                    $sdkUm = Join-Path $sdkInclude "um"
                    $sdkUcrt = Join-Path $sdkInclude "ucrt"
                    $sdkShared = Join-Path $sdkInclude "shared"
                    
                    if (Test-Path $sdkUm) { 
                        $includePaths += $sdkUm
                        Write-Host "[INFO] Windows SDK UM: $sdkUm" -ForegroundColor Green
                    }
                    if (Test-Path $sdkUcrt) { 
                        $includePaths += $sdkUcrt
                        Write-Host "[INFO] Windows SDK UCRT: $sdkUcrt" -ForegroundColor Green
                    }
                    if (Test-Path $sdkShared) { 
                        $includePaths += $sdkShared
                        Write-Host "[INFO] Windows SDK Shared: $sdkShared" -ForegroundColor Green
                    }
                    Write-Host "[INFO] Windows SDK versión: $windowsSdkVersion" -ForegroundColor Cyan
                    break
                }
            }
        }
        
        if ($includePaths.Count -gt 0) {
            $newInclude = $includePaths -join ";"
            if ($env:INCLUDE) {
                # Agregar al inicio para que tenga prioridad sobre rutas del sistema
                $env:INCLUDE = "$newInclude;$env:INCLUDE"
            } else {
                $env:INCLUDE = $newInclude
            }
            Write-Host "[OK] Rutas de headers de C++ configuradas correctamente" -ForegroundColor Green
            Write-Host "[INFO] Total de rutas de include: $($includePaths.Count)" -ForegroundColor Cyan
            
            # También configurar LIB si no está configurado
            if (-not $env:LIB) {
                $libPaths = @()
                $msvcLib = Join-Path $msvcBasePath "lib\x64"
                $atlmfcLib = Join-Path $msvcBasePath "atlmfc\lib\x64"
                $sharedLib = Join-Path $vcPath "lib"
                
                if (Test-Path $msvcLib) { $libPaths += $msvcLib }
                if (Test-Path $atlmfcLib) { $libPaths += $atlmfcLib }
                if (Test-Path $sharedLib) { $libPaths += $sharedLib }
                
                if ($libPaths.Count -gt 0) {
                    $env:LIB = $libPaths -join ";"
                    Write-Host "[OK] Rutas de librerías configuradas" -ForegroundColor Green
                }
            }
        } else {
            Write-Host "[ADVERTENCIA] No se encontraron rutas de headers de Visual Studio" -ForegroundColor Yellow
            Write-Host "[INFO] Verifica que Visual Studio esté correctamente instalado" -ForegroundColor Yellow
        }
    } catch {
        Write-Host "[ADVERTENCIA] Error al configurar rutas de headers: $_" -ForegroundColor Yellow
        Write-Host "[INFO] Stack trace: $($_.ScriptStackTrace)" -ForegroundColor Gray
    }
}

# Configurar flags para CUDA si se necesita workaround (compilador muy nuevo)
# Usamos variables de entorno en lugar de modificar archivos del sistema (requiere permisos de admin)
$cudaHostConfigPath = $null
if ($needsCudaWorkaround -or $vsYear -eq 2024) {
    if ($needsCudaWorkaround) {
        Write-Host "[INFO] Aplicando workaround para MSVC $msvcVersion con CUDA 12.1" -ForegroundColor Yellow
        Write-Host "[INFO] Usando flag -allow-unsupported-compiler (no se modificarán archivos del sistema)" -ForegroundColor Cyan
    } else {
        Write-Host "[INFO] Visual Studio 2024 detectado - Aplicando workaround para CUDA 12.1" -ForegroundColor Yellow
    }
    
    # Configurar flags de CUDA/nvcc para permitir compilador no soportado
    # PyTorch respeta estas variables de entorno
    $env:CUDAFLAGS = "-allow-unsupported-compiler"
    $env:NVCC_PREPEND_FLAGS = "-allow-unsupported-compiler"
    $env:NVCC_APPEND_FLAGS = "-allow-unsupported-compiler"
    
    # Asegurar que nvcc tenga acceso a las rutas de headers
    if ($env:INCLUDE) {
        # nvcc necesita que INCLUDE esté configurado para encontrar crtdefs.h y otros headers
        $env:CUDA_NVCC_INCLUDE = $env:INCLUDE
        Write-Host "[INFO] Configurando CUDA_NVCC_INCLUDE con rutas de headers" -ForegroundColor Cyan
    }
    
    # También configurar para que PyTorch lo use
    $env:TORCH_CUDA_ARCH_LIST = "7.0;7.5;8.0;8.6;8.9;9.0"
    
    Write-Host "[OK] Flags de CUDA configurados: -allow-unsupported-compiler" -ForegroundColor Green
    
    # Intentar modificar host_config.h si tenemos permisos (opcional, el flag debería ser suficiente)
    if ($env:CUDA_HOME) {
        $cudaHostConfigPath = Join-Path $env:CUDA_HOME "include\crt\host_config.h"
        if (Test-Path $cudaHostConfigPath) {
            try {
                # Intentar leer el archivo para verificar permisos
                $testContent = Get-Content $cudaHostConfigPath -TotalCount 1 -ErrorAction Stop
                Write-Host "[INFO] Verificando permisos para modificar host_config.h..." -ForegroundColor Cyan
                
                # Si podemos leer, intentar modificar (solo si el flag no funciona)
                # Por ahora solo verificamos permisos, la modificación se hará solo si es necesario
                Write-Host "[INFO] Permisos de lectura OK. Modificación solo si el flag no funciona." -ForegroundColor Green
            } catch {
                Write-Host "[ADVERTENCIA] Sin permisos para modificar host_config.h: $_" -ForegroundColor Yellow
                Write-Host "[INFO] Usando solo flags de entorno. Si falla, ejecuta como Administrador." -ForegroundColor Yellow
            }
        }
    }
}

# Instalar causal-conv1d (requisito de mamba-ssm)
Write-Host "`n=== Instalando causal-conv1d ===" -ForegroundColor Cyan
Write-Host "NOTA: Esto puede tardar varios minutos mientras compila..." -ForegroundColor Yellow

# Configurar flags de compilacion adicionales
$env:TORCH_CUDA_ARCH_LIST = "7.0;7.5;8.0;8.6;8.9;9.0"
if (-not $env:DISTUTILS_USE_SDK) {
    $env:DISTUTILS_USE_SDK = "1"
}
# Configurar estandar C++17 para soportar operadores alternativos
if (-not $env:_CL_) {
    $env:_CL_ = "/std:c++17 /permissive-"
}
if (-not $env:CXXFLAGS) {
    $env:CXXFLAGS = "/std:c++17"
}

# Configurar variables de entorno para PyTorch CUDA extensions
# Remover flags de optimización no soportadas por MSVC (-O3 -> /O2)
$env:CFLAGS = "/O2"
$env:CXXFLAGS = "$env:CXXFLAGS /O2"

# Verificar que las rutas de headers estén configuradas antes de compilar
if ($env:INCLUDE) {
    Write-Host "[INFO] Verificando configuración de headers antes de compilar..." -ForegroundColor Cyan
    $includePaths = $env:INCLUDE -split ";"
    $hasUcrt = $false
    $hasWindowsSdk = $false
    foreach ($path in $includePaths) {
        if ($path -match "ucrt" -and (Test-Path $path)) {
            $hasUcrt = $true
            Write-Host "[OK] UCRT encontrado: $path" -ForegroundColor Green
        }
        if ($path -match "Windows Kits" -and (Test-Path $path)) {
            $hasWindowsSdk = $true
            Write-Host "[OK] Windows SDK encontrado: $path" -ForegroundColor Green
        }
    }
    if (-not $hasUcrt) {
        Write-Host "[ADVERTENCIA] UCRT no encontrado en rutas de include" -ForegroundColor Yellow
        Write-Host "[INFO] Esto puede causar errores con crtdefs.h" -ForegroundColor Yellow
    }
    if (-not $hasWindowsSdk) {
        Write-Host "[ADVERTENCIA] Windows SDK no encontrado en rutas de include" -ForegroundColor Yellow
        Write-Host "[INFO] Esto puede causar errores con headers de Windows" -ForegroundColor Yellow
    }
} else {
    Write-Host "[ERROR] Variable INCLUDE no está configurada!" -ForegroundColor Red
    Write-Host "[INFO] Esto causará errores de compilación" -ForegroundColor Yellow
}

# Intentar primero desde PyPI, luego desde GitHub si falla
$causalInstalled = $false
if ($env:CUDA_HOME) {
    Write-Host "Intentando instalar desde PyPI..." -ForegroundColor Yellow
    Write-Host "Configurando flags de compilacion: C++17" -ForegroundColor Yellow
    pip install causal-conv1d --no-build-isolation 2>&1
    if ($LASTEXITCODE -eq 0) {
        # Verificar que realmente se instalo
        $testResult = python -c "import causal_conv1d; print('OK')" 2>&1
        if ($testResult -match "OK") {
            $causalInstalled = $true
            Write-Host "[OK] causal-conv1d instalado desde PyPI" -ForegroundColor Green
        }
    }
}

# Si falla, intentar desde GitHub (solo si git esta disponible)
if (-not $causalInstalled) {
    $gitPath = Get-Command git.exe -ErrorAction SilentlyContinue
    if ($gitPath) {
        Write-Host "PyPI no funciono, intentando desde GitHub..." -ForegroundColor Yellow
        Write-Host "(Esto puede tardar mas tiempo)" -ForegroundColor Yellow
        if ($env:CUDA_HOME) {
            $env:TORCH_CUDA_ARCH_LIST = "7.0;7.5;8.0;8.6;8.9;9.0"
        }
        
        pip install git+https://github.com/Dao-AILab/causal-conv1d.git --no-build-isolation 2>&1
        if ($LASTEXITCODE -eq 0) {
            # Verificar que realmente se instalo
            $testResult = python -c "import causal_conv1d; print('OK')" 2>&1
            if ($testResult -match "OK") {
                $causalInstalled = $true
                Write-Host "[OK] causal-conv1d instalado desde GitHub" -ForegroundColor Green
            }
        }
    } else {
        Write-Host "[ADVERTENCIA] Git no esta disponible para instalar desde GitHub" -ForegroundColor Yellow
        Write-Host "Instala Git desde: https://git-scm.com/download/win" -ForegroundColor Cyan
    }
}

# Verificar si causal-conv1d se instalo correctamente (solo si no se instalo antes)
if (-not $causalInstalled) {
    $causalCheckScript = @"
try:
    import causal_conv1d
    print('SUCCESS')
except:
    print('FAILED')
"@
    $causalCheckScript | Out-File -FilePath "$env:TEMP\check_causal.py" -Encoding utf8
    $causalCheck = python "$env:TEMP\check_causal.py" 2>&1
    Remove-Item "$env:TEMP\check_causal.py" -ErrorAction SilentlyContinue
    if ($causalCheck -match "SUCCESS") {
        Write-Host "[OK] causal-conv1d instalado correctamente" -ForegroundColor Green
        $causalInstalled = $true
    } else {
        Write-Host "[ERROR] causal-conv1d no se pudo instalar." -ForegroundColor Red
        if (-not $hasCompiler) {
            Write-Host "`nEl problema es que necesitas un compilador C++ para construir estos paquetes." -ForegroundColor Yellow
            Write-Host "Instala Visual Studio Build Tools desde:" -ForegroundColor Yellow
            Write-Host "  https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2022" -ForegroundColor Cyan
            Write-Host "Selecciona 'Desktop development with C++' durante la instalacion." -ForegroundColor Yellow
            Write-Host "Despues, reinicia PowerShell y vuelve a ejecutar este script." -ForegroundColor Yellow
        } else {
            Write-Host "Revisa los errores anteriores para mas detalles." -ForegroundColor Yellow
        }
    }
}

# Instalar mamba-ssm
Write-Host "`n=== Instalando mamba-ssm ===" -ForegroundColor Cyan
Write-Host "NOTA: Esto puede tardar varios minutos mientras compila..." -ForegroundColor Yellow
Write-Host "[INFO] Triton no está disponible en Windows, se intentará instalar sin esa dependencia" -ForegroundColor Yellow

# Intentar primero desde PyPI, luego desde GitHub si falla
$mambaInstalled = $false
if ($env:CUDA_HOME) {
    Write-Host "Intentando instalar desde PyPI..." -ForegroundColor Yellow
    Write-Host "Configurando flags de compilacion: C++17" -ForegroundColor Yellow
    
    # Intentar instalar sin triton (no disponible en Windows)
    # Primero instalar dependencias básicas
    pip install einops transformers --quiet 2>&1 | Out-Null
    
    # Intentar instalar mamba-ssm sin triton
    pip install mamba-ssm --no-build-isolation --no-deps 2>&1 | Out-Host
    if ($LASTEXITCODE -eq 0) {
        # Instalar dependencias manualmente (excepto triton)
        pip install einops transformers packaging ninja --quiet 2>&1 | Out-Null
        
        # Verificar que realmente se instalo
        $testResult = python -c "import mamba_ssm; print('OK')" 2>&1
        if ($testResult -match "OK") {
            $mambaInstalled = $true
            Write-Host "[OK] mamba-ssm instalado desde PyPI" -ForegroundColor Green
        }
    } else {
        # Si falla, intentar con --no-deps y luego instalar dependencias
        Write-Host "[INFO] Reintentando instalación sin dependencias..." -ForegroundColor Yellow
        pip install mamba-ssm --no-build-isolation --no-deps 2>&1 | Out-Host
        if ($LASTEXITCODE -eq 0) {
            pip install einops transformers packaging ninja --quiet 2>&1 | Out-Null
            $testResult = python -c "import mamba_ssm; print('OK')" 2>&1
            if ($testResult -match "OK") {
                $mambaInstalled = $true
                Write-Host "[OK] mamba-ssm instalado desde PyPI (sin triton)" -ForegroundColor Green
            }
        }
    }
}

# Si falla, intentar desde GitHub (solo si git esta disponible)
if (-not $mambaInstalled) {
    $gitPath = Get-Command git.exe -ErrorAction SilentlyContinue
    if ($gitPath) {
        Write-Host "PyPI no funciono, intentando desde GitHub..." -ForegroundColor Yellow
        Write-Host "(Esto puede tardar mas tiempo)" -ForegroundColor Yellow
        Write-Host "[ADVERTENCIA] mamba-ssm desde GitHub requiere triton, que no está disponible en Windows" -ForegroundColor Yellow
        Write-Host "[INFO] Se intentará instalar, pero puede fallar por falta de triton" -ForegroundColor Yellow
        
        if ($env:CUDA_HOME) {
            $env:TORCH_CUDA_ARCH_LIST = "7.0;7.5;8.0;8.6;8.9;9.0"
        }
        
        # Intentar instalar sin triton
        pip install git+https://github.com/state-spaces/mamba.git --no-build-isolation --no-deps 2>&1 | Out-Host
        if ($LASTEXITCODE -eq 0) {
            # Instalar dependencias manualmente
            pip install einops transformers packaging ninja --quiet 2>&1 | Out-Null
            
            # Verificar que realmente se instalo
            $testResult = python -c "import mamba_ssm; print('OK')" 2>&1
            if ($testResult -match "OK") {
                $mambaInstalled = $true
                Write-Host "[OK] mamba-ssm instalado desde GitHub (sin triton)" -ForegroundColor Green
            }
        }
    } else {
        Write-Host "[ADVERTENCIA] Git no esta disponible para instalar desde GitHub" -ForegroundColor Yellow
        Write-Host "Instala Git desde: https://git-scm.com/download/win" -ForegroundColor Cyan
    }
}

# Verificar si mamba-ssm se instalo correctamente (solo si no se instalo antes)
if (-not $mambaInstalled) {
    $mambaCheckScript = @"
try:
    import mamba_ssm
    print('SUCCESS')
except:
    print('FAILED')
"@
    $mambaCheckScript | Out-File -FilePath "$env:TEMP\check_mamba.py" -Encoding utf8
    $mambaCheck = python "$env:TEMP\check_mamba.py" 2>&1
    Remove-Item "$env:TEMP\check_mamba.py" -ErrorAction SilentlyContinue
    if ($mambaCheck -match "SUCCESS") {
        Write-Host "[OK] mamba-ssm instalado correctamente" -ForegroundColor Green
        $mambaInstalled = $true
    } else {
        Write-Host "[ERROR] mamba-ssm no se pudo instalar." -ForegroundColor Red
        if (-not $hasCompiler) {
            Write-Host "`nEl problema es que necesitas un compilador C++ para construir estos paquetes." -ForegroundColor Yellow
            Write-Host "Instala Visual Studio Build Tools desde:" -ForegroundColor Yellow
            Write-Host "  https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2022" -ForegroundColor Cyan
            Write-Host "Selecciona 'Desktop development with C++' durante la instalacion." -ForegroundColor Yellow
            Write-Host "Despues, reinicia PowerShell y vuelve a ejecutar este script." -ForegroundColor Yellow
        } else {
            Write-Host "Revisa los errores anteriores para mas detalles." -ForegroundColor Yellow
        }
    }
}

# Nota: Ya no modificamos host_config.h, usamos flags de entorno en su lugar

Write-Host "`n=== Instalacion completada! ===" -ForegroundColor Green

# Verificar instalacion final
$verifyScript = @"
try:
    import torch
    print(f'[OK] PyTorch {torch.__version__}')
    if torch.cuda.is_available():
        print(f'[OK] CUDA disponible: {torch.version.cuda}')
    else:
        print('[ADVERTENCIA] CUDA no disponible')
    import mamba_ssm
    print('[OK] mamba_ssm instalado correctamente')
    import causal_conv1d
    print('[OK] causal_conv1d instalado correctamente')
    print('[OK] Todo funciona correctamente')
except Exception as e:
    print(f'[ERROR] {e}')
    import traceback
    traceback.print_exc()
"@
$verifyScript | Out-File -FilePath "$env:TEMP\verify_install.py" -Encoding utf8

Write-Host "Verificando instalacion..." -ForegroundColor Cyan
python "$env:TEMP\verify_install.py"
Remove-Item "$env:TEMP\verify_install.py" -ErrorAction SilentlyContinue

Write-Host "`n=== Solucion de problemas ===" -ForegroundColor Cyan
Write-Host "Si hubo errores durante la instalacion:" -ForegroundColor White
Write-Host "1. Asegurate de que CUDA 12.1 este instalado y configurado:" -ForegroundColor Yellow
Write-Host "   - Ejecuta: .\setup_cuda.ps1" -ForegroundColor Yellow
Write-Host "   - Verifica: nvcc --version" -ForegroundColor Yellow
Write-Host "2. Si PyTorch se instalo como CPU-only, desinstala y reinstala:" -ForegroundColor Yellow
Write-Host "   - pip uninstall torch torchvision torchaudio" -ForegroundColor Yellow
Write-Host "   - pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121" -ForegroundColor Yellow
Write-Host "3. Si causal-conv1d o mamba-ssm fallan por falta de compilador C++:" -ForegroundColor Yellow
Write-Host "   - Instala Visual Studio Build Tools desde:" -ForegroundColor Yellow
Write-Host "     https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2022" -ForegroundColor Cyan
Write-Host "   - Durante la instalacion, selecciona 'Desktop development with C++'" -ForegroundColor Yellow
Write-Host "   - Reinicia PowerShell y vuelve a ejecutar este script" -ForegroundColor Yellow
Write-Host "4. Si falla con error 'and' operator:" -ForegroundColor Yellow
Write-Host "   - Instala Git desde: https://git-scm.com/download/win" -ForegroundColor Cyan
Write-Host "   - Luego instala manualmente desde GitHub:" -ForegroundColor Yellow
Write-Host "     pip install git+https://github.com/Dao-AILab/causal-conv1d.git" -ForegroundColor Cyan
Write-Host "     pip install git+https://github.com/state-spaces/mamba.git" -ForegroundColor Cyan
Write-Host "5. Si tienes MSVC 14.40+ o Visual Studio 2024 con CUDA 12.1:" -ForegroundColor Yellow
Write-Host "   - CUDA 12.1 solo soporta oficialmente hasta MSVC 14.39" -ForegroundColor Yellow
Write-Host "   - Este script aplica el flag -allow-unsupported-compiler automáticamente" -ForegroundColor Yellow
Write-Host "   - Si aún falla, ejecuta PowerShell como Administrador" -ForegroundColor Yellow
Write-Host "   - Alternativas:" -ForegroundColor Yellow
Write-Host "     * Usar una versión anterior de MSVC (14.39 o menor)" -ForegroundColor Cyan
Write-Host "     * Actualizar a CUDA 12.4+ que soporta compiladores más nuevos" -ForegroundColor Cyan
Write-Host "6. Alternativa: Usar versiones precompiladas (si estan disponibles):" -ForegroundColor Yellow
Write-Host "   - Verifica releases en GitHub para wheels precompilados" -ForegroundColor Yellow
Write-Host "   - https://github.com/Dao-AILab/causal-conv1d/releases" -ForegroundColor Cyan

