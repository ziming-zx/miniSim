@echo off
setlocal
cd /d "%~dp0"
for /f "tokens=*" %%i in ('"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "VS=%%i"
if not defined VS exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /O2 /openmp /arch:AVX2 /fp:precise /EHsc /std:c++17 /LD /Fo"%TEMP%\minisim_variable.obj" variable.cpp /link /OUT:variable.dll /IMPLIB:"%TEMP%\minisim_variable.lib"

