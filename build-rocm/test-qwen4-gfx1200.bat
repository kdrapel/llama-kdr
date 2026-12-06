@echo off
setlocal EnableDelayedExpansion

set "ROOT=%~dp0.."
set "BIN=%~dp0bin"
set "MODEL=D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
set "DFLASH_MODEL=D:/40-49 Assets/44 AI Models/Qwen4/dflash2-Qwen4-35B-A3B-Q8_0.gguf"

set "CTX=131072"
set "GGML_CUDA_DISABLE_GRAPHS=1"
set "COMMON_FLAGS=-ctk q8_0 -ctv q8_0 -fa on -b 2048"
set "SERVER_KV_FLAGS=-cti q8_0 --kv-dynamic"
set "SERVER_THREADS=-t 8 -tb 8 --poll 100"
set "SAMPLE_FLAGS=--temp 0.6 --top-p 0.95 --top-k 20"
set "MTP_FLAGS=--spec-type draft-mtp --spec-draft-n-max 2"
if exist "%DFLASH_MODEL%" (
    set "SPEC_FLAGS=--spec-type draft-dflash -md "%DFLASH_MODEL%" --spec-draft-n-max 3 --spec-draft-feature-source attn_mix --spec-draft-n-ctx 4096"
    set "SPEC_DESC=DFlash2 Q8_0 n_max=3 attn_mix dft-ctx=4k"
) else (
    set "SPEC_FLAGS=%MTP_FLAGS%"
    set "SPEC_DESC=MTP2 on GPU"
)

if not exist "%BIN%\llama-bench.exe" (
    echo [ERROR] Missing %BIN%\llama-bench.exe - run build-rocm-inc.ps1 first.
    exit /b 1
)
if not exist "%MODEL%" (
    echo [ERROR] Model not found: %MODEL%
    exit /b 1
)

set "MODE=%~1"
if not "%MODE%"=="" goto :dispatch

echo ======================================================================
echo  Qwen4-35B-A3B gfx1200 (RX 9060 XT 16GB) - 128k ctx Tuned Launcher
echo ======================================================================
echo   1. server         - Recommended: 128k ctx, -ncmoe 6, -ub 512, --kv-compression light, --kv-dynamic, -cti q8_0, %SPEC_DESC%
echo   2. server-tight   - Tight VRAM: same as above with -ncmoe 15 (minimal desktop apps)
echo   3. server-safe    - Long OpenCode (32k-128k): -ncmoe 17, -ub 512, -cti q8_0 (fits 16GB VRAM)
echo   4. server-256k    - Ultra-long 256k ctx: -ncmoe 14, -ub 512, -cti q8_0, --kv-offload-sparse
echo   5. bench-8k-16k   - llama-bench: tuned 128k fit at d=0, 8192, 16384
echo   6. server-profile - Same as option 3 with GGML_CUDA_PROFILE=200 GPU op telemetry
echo ======================================================================
set /p "CHOICE=Select option [1-6]: "
if "%CHOICE%"=="1" set "MODE=server"
if "%CHOICE%"=="2" set "MODE=server-tight"
if "%CHOICE%"=="3" set "MODE=server-safe"
if "%CHOICE%"=="4" set "MODE=server-256k"
if "%CHOICE%"=="5" set "MODE=bench-8k-16k"
if "%CHOICE%"=="6" set "MODE=server-profile"

:dispatch
if /i "%MODE%"=="server" goto :server
if /i "%MODE%"=="server-tight" goto :server_tight
if /i "%MODE%"=="server-safe" goto :server_safe
if /i "%MODE%"=="server-256k" goto :server_256k
if /i "%MODE%"=="bench-8k-16k" goto :bench_8k_16k
if /i "%MODE%"=="server-profile" goto :server_profile

echo [ERROR] Unknown mode: %MODE%
echo Usage: %~nx0 [server^|server-tight^|server-safe^|server-256k^|bench-8k-16k^|server-profile]
exit /b 1

:server
echo.
echo [INFO] Starting llama-server (128k ctx, -np 1, -ncmoe 6, -ub 512, --kv-compression light, --kv-dynamic, -cti q8_0, %SPEC_DESC%)...
echo [INFO] Server URL: http://127.0.0.1:9090
"%BIN%\llama-server.exe" ^
    -m "%MODEL%" ^
    -c %CTX% -np 1 ^
    -fit off -ngl 42 -ncmoe 6 ^
    -lm none -ub 512 ^
    %COMMON_FLAGS% ^
    %SERVER_KV_FLAGS% ^
    --kv-compression light ^
    %SERVER_THREADS% ^
    %SAMPLE_FLAGS% ^
    %SPEC_FLAGS% ^
    --host 127.0.0.1 --port 9090
goto :done

:server_tight
echo.
echo [INFO] Starting llama-server (128k ctx, -np 1, -ncmoe 15, -ub 512, --kv-compression light, -cti q8_0, %SPEC_DESC%)...
echo [INFO] Server URL: http://127.0.0.1:9090
"%BIN%\llama-server.exe" ^
    -m "%MODEL%" ^
    -c %CTX% -np 1 ^
    -fit off -ngl 42 -ncmoe 15 ^
    -lm none -ub 512 ^
    %COMMON_FLAGS% ^
    %SERVER_KV_FLAGS% ^
    --kv-compression light ^
    %SERVER_THREADS% ^
    %SAMPLE_FLAGS% ^
    %SPEC_FLAGS% ^
    --host 127.0.0.1 --port 9090
goto :done

:server_safe
echo.
echo [INFO] Starting llama-server (128k ctx, -np 1, -ncmoe 17, -ub 512, -cti q8_0, %SPEC_DESC%, -lm none)...
echo [INFO] Server URL: http://127.0.0.1:9090
"%BIN%\llama-server.exe" ^
    -m "%MODEL%" ^
    -c %CTX% -np 1 ^
    -fit off -ngl 42 -ncmoe 17 ^
    -lm none -ub 512 ^
    %COMMON_FLAGS% ^
    %SERVER_KV_FLAGS% ^
    %SERVER_THREADS% ^
    %SAMPLE_FLAGS% ^
    %SPEC_FLAGS% ^
    --host 127.0.0.1 --port 9090
goto :done

:server_256k
echo.
echo [INFO] Starting llama-server (256k ctx, -np 1, -ncmoe 14, -ub 512, -cti q8_0, --kv-offload-sparse, %SPEC_DESC%)...
echo [INFO] Server URL: http://127.0.0.1:9090
"%BIN%\llama-server.exe" ^
    -m "%MODEL%" ^
    -c 262144 -np 1 ^
    -fit off -ngl 42 -ncmoe 14 ^
    -lm none -ub 512 ^
    %COMMON_FLAGS% ^
    %SERVER_KV_FLAGS% ^
    --kv-offload-sparse ^
    %SERVER_THREADS% ^
    %SAMPLE_FLAGS% ^
    %SPEC_FLAGS% ^
    --host 127.0.0.1 --port 9090
goto :done

:server_profile
echo.
echo [INFO] Starting llama-server with GGML_CUDA_PROFILE=200 GPU op telemetry...
echo [INFO] Server URL: http://127.0.0.1:9090
set "GGML_CUDA_PROFILE=200"
"%BIN%\llama-server.exe" ^
    -m "%MODEL%" ^
    -c %CTX% -np 1 ^
    -fit off -ngl 42 -ncmoe 17 ^
    -lm none -ub 512 ^
    %COMMON_FLAGS% ^
    %SERVER_KV_FLAGS% ^
    %SERVER_THREADS% ^
    %SAMPLE_FLAGS% ^
    %SPEC_FLAGS% ^
    --host 127.0.0.1 --port 9090
goto :done

:bench_8k_16k
echo.
echo [INFO] Running tuned llama-bench at 128k fit (d=0, 8192, 16384)...
"%BIN%\llama-bench.exe" ^
    -m "%MODEL%" ^
    -fitc %CTX% -fitt 256 ^
    -lm none -ub 1024 ^
    %COMMON_FLAGS% ^
    -t 6 ^
    -p 2048 -n 128 -d 0,8192,16384 -r 2
goto :done

:done
echo.
echo [DONE] Exit code: %ERRORLEVEL%
endlocal
