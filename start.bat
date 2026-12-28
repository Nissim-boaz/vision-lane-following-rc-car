@echo off
rem Double-click to open the program. The first time it also installs what the program needs (requirements.txt).
rem It opens with the page for the phone: scan the code on the title screen. Other options go on to simulate.py too.
title The Amazing Race
cd /d "%~dp0"

rem Windows has a "python" that only opens the Microsoft Store, so try whether it really runs
set "PY=python"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 9))" >nul 2>nul && goto found
set "PY=py -3"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 9))" >nul 2>nul && goto found
echo Python 3 is not installed.
echo Get it at https://www.python.org/downloads/ and tick "Add python.exe to PATH" while installing.
echo Then double-click this file again.
goto failed

:found
%PY% -c "import cv2, numpy, pygame" >nul 2>nul && goto run
echo The first time only: installing what the program needs. This takes a few minutes.
%PY% -m pip install -r requirements.txt && goto run
echo.
echo The installation did not work. Is this computer connected to the internet?
goto failed

:run
%PY% simulate.py --phone %*
if not errorlevel 1 exit /b 0
echo.
echo The program stopped because of an error. What happened is written above.

:failed
echo.
pause
exit /b 1
