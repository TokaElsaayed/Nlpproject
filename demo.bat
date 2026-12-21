@echo off
rem Paraphrase demo GUI: double-click this file, or type  demo  in c:\nlpproject
rem Options are passed on, e.g.  demo --share   or   demo --models E:\my\models
"D:\nlpenv\Scripts\python.exe" "%~dp0run_demo.py" %*
if errorlevel 1 pause
