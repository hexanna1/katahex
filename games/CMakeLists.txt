set(DEFAULT_GAME HEX CACHE STRING "Default game family")

find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)
find_library(ZIP_LIBRARY zip REQUIRED)
find_path(ZIP_INCLUDE_DIR zip.h REQUIRED)
add_executable(katahex
  main.cpp
  core/global.cpp core/base64.cpp core/bsearch.cpp core/commandloop.cpp
  core/config_parser.cpp core/datetime.cpp core/fancymath.cpp core/fileutils.cpp
  core/hash.cpp core/logger.cpp core/mainargs.cpp core/makedir.cpp core/md5.cpp core/multithread.cpp
  core/parallel.cpp core/rand.cpp core/rand_helpers.cpp core/sha2.cpp core/test.cpp
  core/threadsafecounter.cpp core/threadsafequeue.cpp core/timer.cpp
  game/board.cpp game/benty.cpp game/rules.cpp game/gamelogic.cpp game/ypruning.cpp
  game/randomopening.cpp game/boardhistory.cpp game/graphhash.cpp
  dataio/sgf.cpp dataio/numpywrite.cpp dataio/trainingwrite.cpp dataio/loadmodel.cpp dataio/homedata.cpp dataio/files.cpp
  neuralnet/nninputs.cpp neuralnet/modelversion.cpp neuralnet/nneval.cpp neuralnet/nativebackend.cpp
  search/timecontrols.cpp search/searchparams.cpp search/mutexpool.cpp search/search.cpp search/searchnode.cpp
  search/searchresults.cpp search/searchhelpers.cpp search/searchexplorehelpers.cpp search/searchmultithreadhelpers.cpp
  search/searchnnhelpers.cpp search/searchtimehelpers.cpp search/searchupdatehelpers.cpp search/asyncbot.cpp
  search/distributiontable.cpp search/localpattern.cpp search/searchnodetable.cpp search/subtreevaluebiastable.cpp
  search/patternbonustable.cpp search/analysisdata.cpp search/reportedsearchvalues.cpp
  program/setup.cpp program/playutils.cpp program/playsettings.cpp program/play.cpp program/selfplaymanager.cpp
  command/commandline.cpp command/analysis.cpp command/batchrawnn.cpp
  command/gtp.cpp command/match.cpp command/selfplay.cpp
)
target_compile_features(katahex PRIVATE cxx_std_17)
target_compile_definitions(katahex PRIVATE NO_GIT_REVISION KATAHEX
  KG_BACKEND="${backend_name}" USE_${USE_BACKEND}_BACKEND
  COMPILE_MAX_BOARD_LEN=${COMPILE_MAX_BOARD_LEN} DEFAULT_GAME_${DEFAULT_GAME})
target_include_directories(katahex PRIVATE external external/tclap-1.2.5/include
  external/filesystem-1.5.8/include "${ZIP_INCLUDE_DIR}")
# Keep the backend's SDKs and linker settings private to the inference library.
add_dependencies(katahex katago)
target_link_libraries(katahex PRIVATE "$<TARGET_LINKER_FILE:katago>" ZLIB::ZLIB "${ZIP_LIBRARY}" Threads::Threads)

if(APPLE)
  set(runtime_path "@loader_path")
else()
  set(runtime_path "$ORIGIN")
endif()
set_target_properties(katahex PROPERTIES OUTPUT_NAME katago RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "${runtime_path}")
