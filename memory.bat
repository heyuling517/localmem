@echo off
setlocal
set MEM_DIR=D:\iFlowProject\localmem
pushd "%MEM_DIR%"
python memory.py %*
popd
endlocal
