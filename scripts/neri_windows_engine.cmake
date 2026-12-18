# Run after Flutter has copied its runtime. Never modify the SDK's cached DLL.
# The existing guard validates both the original engine and a guarded rerun.
install(CODE "
  if(CMAKE_INSTALL_CONFIG_NAME STREQUAL \"Release\")
    find_program(NERI_ENGINE_PYTHON NAMES python.exe python python3
      HINTS \"${CMAKE_CURRENT_LIST_DIR}/../toolkit\")
    if(NOT NERI_ENGINE_PYTHON)
      message(FATAL_ERROR \"Python is required to verify the Neri Windows release engine\")
    endif()
    set(neri_engine \"${INSTALL_BUNDLE_LIB_DIR}/flutter_windows.dll\")
    execute_process(
      COMMAND \"\${NERI_ENGINE_PYTHON}\" -B \"${CMAKE_CURRENT_LIST_DIR}/flutter_accessibility_hotfix.py\"
              \"\${neri_engine}\" \"\${neri_engine}\"
      RESULT_VARIABLE guard_status)
    if(NOT guard_status EQUAL 0)
      message(FATAL_ERROR \"Neri engine check failed. Verify the Flutter SDK version and engine hash.\")
    endif()
  endif()
" COMPONENT Runtime)
