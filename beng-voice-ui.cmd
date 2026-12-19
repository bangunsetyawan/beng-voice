@echo off
REM beng-voice Studio Narasi - Web UI lokal satu-klik
REM Tambah argumen --host 0.0.0.0 agar bisa dibuka dari HP via Tailscale.
cd /d "%~dp0"
title beng-voice Web UI
python webui\server.py %*
if errorlevel 1 pause
