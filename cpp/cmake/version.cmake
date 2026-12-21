# Writes the commit of the solver sources into a header, at every build and only when it changed:
#   cmake -DGIT=<git> -DROOT=<repository> -DOUT=<header> -P version.cmake
# The commit is the last one that touched the solver sources, not HEAD: a commit that leaves them alone does not change the
# executable. "-modified": the sources differ from it. "unknown": no git, or no repository (a source archive).
set(commit "unknown")
if(GIT)
  set(sources cpp CMakeLists.txt CMakePresets.json)
  execute_process(COMMAND "${GIT}" -C "${ROOT}" log -1 --format=%h --abbrev=12 -- ${sources}
                  RESULT_VARIABLE failed OUTPUT_VARIABLE hash OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(NOT failed AND NOT hash STREQUAL "")
    set(commit "${hash}")
    execute_process(COMMAND "${GIT}" -C "${ROOT}" status --porcelain --untracked-files=no -- ${sources}
                    OUTPUT_VARIABLE changed OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(NOT changed STREQUAL "")
      set(commit "${commit}-modified")
    endif()
  endif()
endif()
file(WRITE "${OUT}.in" "#define FV_GIT_COMMIT \"${commit}\"\n")
configure_file("${OUT}.in" "${OUT}" COPYONLY)
