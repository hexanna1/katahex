# Use the same backend sources, generated files, compiler settings and dependencies as KataGo.
set(COMPILE_MAX_BOARD_LEN 19 CACHE STRING "Maximum supported board edge length")
set(CMAKE_POSITION_INDEPENDENT_CODE ON) # Includes the optional ROCm object libraries.
list(FILTER KATAGO_SOURCES INCLUDE REGEX "^(core/|game/|dataio/homedata[.]cpp$|neuralnet/(desc|modelversion|nninputs|sgfmetadata)[.]cpp$)")
add_library(katago SHARED "${CMAKE_CURRENT_LIST_DIR}/bridge.cpp" ${KATAGO_SOURCES} ${NEURALNET_BACKEND_SOURCES})
target_include_directories(katago PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(katago PRIVATE KATAGOMO_NATIVE COMPILE_MAX_BOARD_LEN=${COMPILE_MAX_BOARD_LEN})
string(TOLOWER "${USE_BACKEND}" backend_name)
set_target_properties(katago PROPERTIES OUTPUT_NAME "katagoinference_${backend_name}"
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

add_subdirectory(../games games)

if(USE_BACKEND STREQUAL "METAL")
  set_target_properties(katago PROPERTIES LINKER_LANGUAGE Swift)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_LIST_DIR}/metal-trunk.metal"
    "${CMAKE_CURRENT_LIST_DIR}/metal-stem.metal"
    "${CMAKE_CURRENT_LIST_DIR}/metal-cnn.metal")
  file(READ "${CMAKE_CURRENT_LIST_DIR}/metal-trunk.metal" packed_metal_trunk)
  file(READ "${CMAKE_CURRENT_LIST_DIR}/metal-stem.metal" packed_metal_stem)
  file(READ "${CMAKE_CURRENT_LIST_DIR}/metal-cnn.metal" packed_metal_cnn)
  configure_file("${CMAKE_CURRENT_LIST_DIR}/metal-shaders.swift.in" metal-shaders.swift @ONLY)
  target_compile_definitions(KataGoSwift PRIVATE KATAGOMO_NATIVE)
  target_sources(KataGoSwift PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/metal-geometry.swift"
    "${CMAKE_CURRENT_BINARY_DIR}/metal-shaders.swift"
    "${CMAKE_CURRENT_LIST_DIR}/metal-direct.swift"
    "${CMAKE_CURRENT_LIST_DIR}/metal-packed-trunk.swift"
    "${CMAKE_CURRENT_LIST_DIR}/metal-cnn.swift"
    "${CMAKE_CURRENT_LIST_DIR}/benty-mixed.swift")
endif()
