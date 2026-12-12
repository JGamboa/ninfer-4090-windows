@echo off
:: Qwen4-35B-A3B on one RTX 4090: ninfer-serve with the KV cache in host RAM (--kv-host).
:: 200000-token context (needs about 2.4 GiB of host RAM for KV on top of the ~21 GiB PLE table),
:: MTP 3 + n-gram chain, prefill chunk 2048 (at least 212992 starts at chunk 2048 with the chain; 333824 without it).
:: OpenAI and Anthropic APIs on http://localhost:8080/v1. Guide: docs\qwen4.md
if "%MODEL%"=="" set MODEL=E:\LLM\qwen4_35b_a3b_mtp1207_a8_rcoQ56.ninfer
set ROOT=%~dp0..
set BIN=%ROOT%\build\apps
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4
set PATH=%BIN%;%ROOT%\build\vcpkg_installed\x64-windows\bin;%CUDA_PATH%\bin;%PATH%

"%BIN%\ninfer-serve.exe" "%MODEL%" ^
    --host 127.0.0.1 --port 8080 --model-id qwen4-35b-a3b ^
    --max-context 200000 --kv-dtype fp8 --kv-host ^
    --prefill-chunk 2048 ^
    --spec mtp --draft-tokens 3 --lm-head-draft ^
    --ngram chain --ngram-max 15

pause
