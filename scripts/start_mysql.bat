@echo off
REM Initialize and start local MySQL under D:\tools\mysql
set MYSQL_HOME=D:\tools\mysql
set MYSQL_BIN=%MYSQL_HOME%\bin
set DATA_DIR=%MYSQL_HOME%\data

if not exist "%MYSQL_BIN%\mysqld.exe" (
  echo MySQL not found at %MYSQL_BIN%\mysqld.exe
  exit /b 1
)

if not exist "%MYSQL_HOME%\my.ini" (
  echo Creating my.ini ...
  (
    echo [mysqld]
    echo basedir=%MYSQL_HOME:\=/%
    echo datadir=%DATA_DIR:\=/%
    echo port=3306
    echo character-set-server=utf8mb4
    echo [client]
    echo port=3306
    echo default-character-set=utf8mb4
  ) > "%MYSQL_HOME%\my.ini"
)

if not exist "%DATA_DIR%\mysql" (
  echo Initializing data directory ...
  "%MYSQL_BIN%\mysqld.exe" --defaults-file="%MYSQL_HOME%\my.ini" --initialize-insecure --console
  if errorlevel 1 exit /b 1
)

echo Starting MySQL ...
start "MySQL" /MIN "%MYSQL_BIN%\mysqld.exe" --defaults-file="%MYSQL_HOME%\my.ini" --console
timeout /t 5 /nobreak >nul
echo MySQL should be listening on 127.0.0.1:3306
echo Root password is empty (initialize-insecure^). Change it later for production.
