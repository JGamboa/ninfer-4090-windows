@echo off
:: Qwen4-35B-A3B on one RTX 4090 for chat: ninfer-serve with MTP 2 + n-gram chain, KV on the GPU.
:: Against qwen4-serve.bat (MTP 3) it is 3-8 % faster on free-form chat (305-313 against 277-305 tok/s) and
:: 6-16 % slower on code and edits: use qwen4-serve.bat for agents and code. Guide: docs\qwen4.md
:: OpenAI and Anthropic APIs on http://localhost:8080/v1.
:: Set MODEL to the artifact (the .part-0001 file must sit next to it). With MTP 2 any MTP weights work.
:: Device KV starts up to --max-context 130048 with MTP 2 and the chain (docs\qwen4.md).
if "%MODEL%"=="" set MODEL=E:\LLM\qwen4_35b_a3b_mtp1207_a8_rcoQ56.ninfer
set ROOT=%~dp0..
set BIN=%ROOT%\build\apps
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4
set PATH=%BIN%;%ROOT%\build\vcpkg_installed\x64-windows\bin;%CUDA_PATH%\bin;%PATH%

"%BIN%\ninfer-serve.exe" "%MODEL%" ^
    --host 127.0.0.1 --port 8080 --model-id qwen4-35b-a3b ^
    --max-context 90112 --kv-capacity auto --kv-dtype fp8 ^
    --spec mtp --draft-tokens 2 --lm-head-draft ^
    --ngram chain --ngram-max 15

pause
