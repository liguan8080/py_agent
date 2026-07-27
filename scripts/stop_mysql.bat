@echo off
REM Stop local MySQL started from D:\tools\mysql
taskkill /IM mysqld.exe /F >nul 2>&1
echo MySQL stopped (if it was running).
