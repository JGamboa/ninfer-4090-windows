@echo off
:: Qwen4-35B-A3B on one RTX 4090: ninfer-serve with MTP 3 + n-gram chain, KV on the GPU.
:: OpenAI and Anthropic APIs on http://localhost:8080/v1. Guide: docs\qwen4.md
:: Default artifact: A8 + dense Q5/Q6 (RCO, not published; docs\qwen4.md). Set MODEL to the artifact (the .part-0001 file must sit next to it). It must carry the MTP weights of
:: 2026-12-07 (all published files do; python -m tools.convert.qwen4_mtp_update updates an older one):
:: with the earlier MTP weights use --draft-tokens 2.
:: Device KV starts up to --max-context 106496 with MTP 3 and the chain (docs\qwen4.md).
if "%MODEL%"=="" set MODEL=E:\LLM\qwen4_35b_a3b_mtp1207_a8_rcoQ56.ninfer
set ROOT=%~dp0..
set BIN=%ROOT%\build\apps
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4
set PATH=%BIN%;%ROOT%\build\vcpkg_installed\x64-windows\bin;%CUDA_PATH%\bin;%PATH%

"%BIN%\ninfer-serve.exe" "%MODEL%" ^
    --host 127.0.0.1 --port 8080 --model-id qwen4-35b-a3b ^
    --max-context 90112 --kv-capacity auto --kv-dtype fp8 ^
    --spec mtp --draft-tokens 3 --lm-head-draft ^
    --ngram chain --ngram-max 15

pause
