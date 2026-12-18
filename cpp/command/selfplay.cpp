#include "../core/global.h"
#include "../core/datetime.h"
#include "../core/fileutils.h"
#include "../core/makedir.h"
#include "../core/config_parser.h"
#include "../core/timer.h"
#include "../dataio/sgf.h"
#include "../dataio/trainingwrite.h"
#include "../dataio/loadmodel.h"
#ifndef KATAHEX
#include "../neuralnet/modelversion.h"
#endif
#include "../search/asyncbot.h"
#include "../program/setup.h"
#include "../program/play.h"
#include "../program/selfplaymanager.h"
#include "../command/commandline.h"
#include "../core/test.h"
#include "../main.h"

#include <chrono>
#include "../command/gamecommand.h"

using namespace std;

int MainCmds::selfplay(const vector<string>& args) {
  Board::initHash();
#ifndef KATAHEX
  ScoreValue::initTables();
#endif
  Rand seedRand;

  ConfigParser cfg;
#ifdef KATAHEX
  string drainFile;
  string resultFile;
#else
  vector<string> overrideConfigArgs;
#endif
  string modelsDir;
  string outputDir;
  int64_t maxGamesTotal = ((int64_t)1) << 62;
  try {
    KataGoCommandLine cmd("Generate training data via self play.");
    cmd.addConfigFileArg("","");
    cmd.addOverrideConfigArg();

    TCLAP::ValueArg<string> modelsDirArg("","models-dir","Dir to poll and load models from",true,string(),"DIR");
    TCLAP::ValueArg<string> outputDirArg("","output-dir","Dir to output files",true,string(),"DIR");
    TCLAP::ValueArg<string> maxGamesTotalArg("","max-games-total","Terminate after this many games",false,string(),"NGAMES");
#ifdef KATAHEX
    TCLAP::ValueArg<string> drainFileArg("","drain-file","Finish active games and exit when this file appears",false,string(),"FILE");
    TCLAP::ValueArg<string> resultFileArg("","result-file","Write the completed game count after flushing replay",false,string(),"FILE");
#endif
    cmd.add(modelsDirArg);
    cmd.add(outputDirArg);
    cmd.add(maxGamesTotalArg);
#ifdef KATAHEX
    cmd.add(drainFileArg);
    cmd.add(resultFileArg);
#endif
    cmd.parseArgs(args);

    modelsDir = modelsDirArg.getValue();
    outputDir = outputDirArg.getValue();
#ifdef KATAHEX
    drainFile = drainFileArg.getValue();
    resultFile = resultFileArg.getValue();
#endif
    string maxGamesTotalStr = maxGamesTotalArg.getValue();
    if(maxGamesTotalStr != "") {
      bool suc = Global::tryStringToInt64(maxGamesTotalStr,maxGamesTotal);
      if(!suc || maxGamesTotal <= 0)
        throw StringError("-max-games-total must be a positive integer");
    }

    auto checkDirNonEmpty = [](const char* flag, const string& s) {
      if(s.length() <= 0)
        throw StringError("Empty directory specified for " + string(flag));
    };
    checkDirNonEmpty("models-dir",modelsDir);
    checkDirNonEmpty("output-dir",outputDir);

    cmd.getConfig(cfg);
#ifndef KATAHEX
    overrideConfigArgs = cmd.getOverrideConfigArgs();
#endif
  }
  catch (TCLAP::ArgException &e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }

  MakeDir::make(outputDir);
  MakeDir::make(modelsDir);

  Logger logger(&cfg);
  //Log to random file name to better support starting/stopping as well as multiple parallel runs
  logger.addFile(outputDir + "/log" + DateTime::getCompactDateTimeString() + "-" + Global::uint64ToHexString(seedRand.nextUInt64()) + ".log");

  logger.write("Self Play Engine starting...");
  logger.write(string("Git revision: ") + Version::getGitRevision());
#ifndef KATAHEX
  KataGoCommandLine::logCommandLine(logger, args);
#endif

  //Load runner settings
  const int numGameThreads = cfg.getInt("numGameThreads",1,16384);
  const string gameSeedBase = Global::uint64ToHexString(seedRand.nextUInt64());

  //Width and height of the board to use when writing data, typically 19
#ifdef KATAHEX
  const int dataBoardLen = cfg.getInt("dataBoardLen",3,127);
#else
  const int dataBoardLen = cfg.getInt("dataBoardLen",3,Board::MAX_LEN);
  const int inputsVersion =
    cfg.contains("inputsVersion") ?
    cfg.getInt("inputsVersion",0,10000) :
    NNModelVersion::getInputsVersion(NNModelVersion::defaultModelVersion);
#endif
  //Max number of games that we will allow to be queued up and not written out
  const int maxDataQueueSize = cfg.getInt("maxDataQueueSize",1,1000000);
  const int maxRowsPerTrainFile = cfg.getInt("maxRowsPerTrainFile",1,100000000);
  const double firstFileRandMinProp = cfg.getDouble("firstFileRandMinProp",0.0,1.0);

  const int64_t logGamesEvery = cfg.getInt64("logGamesEvery",1,1000000);

  const bool switchNetsMidGame = cfg.getBool("switchNetsMidGame");
#ifdef KATAHEX
  SearchParams baseParams = Setup::loadSingleParams(cfg,Setup::SETUP_FOR_OTHER);
  // Each game has its own table. Single-threaded searches need few locks and scan every shard each turn.
  if(baseParams.numThreads == 1)
    baseParams.subtreeValueBiasTableNumShards = 256;

  //Initialize object for randomizing game settings and running games
  PlaySettings playSettings = PlaySettings::loadForSelfplay(cfg);
#else
  const SearchParams baseParams = Setup::loadSingleParams(cfg,Setup::SETUP_FOR_OTHER);

  //Initialize object for randomizing game settings and running games
  const bool isDistributed = false;
  PlaySettings playSettings = PlaySettings::loadForSelfplay(cfg, isDistributed);
#endif
  GameRunner* gameRunner = new GameRunner(cfg, playSettings, logger);
  bool autoCleanupAllButLatestIfUnused = true;
  SelfplayManager* manager = new SelfplayManager(maxDataQueueSize, &logger, logGamesEvery, autoCleanupAllButLatestIfUnused);

  const int minBoardXSizeUsed = gameRunner->getGameInitializer()->getMinBoardXSize();
  const int minBoardYSizeUsed = gameRunner->getGameInitializer()->getMinBoardYSize();
  const int maxBoardXSizeUsed = gameRunner->getGameInitializer()->getMaxBoardXSize();
  const int maxBoardYSizeUsed = gameRunner->getGameInitializer()->getMaxBoardYSize();
  if(dataBoardLen < maxBoardXSizeUsed || dataBoardLen < maxBoardYSizeUsed)
    throw StringError(
      "dataBoardLen " + Global::intToString(dataBoardLen) + " is smaller than the largest board size " +
      Global::intToString(maxBoardXSizeUsed) + "x" + Global::intToString(maxBoardYSizeUsed) +
      " in bSizes, start positions, or hint positions"
    );

#ifndef KATAHEX
  Setup::initializeSession(cfg);

  //Done loading!
  //------------------------------------------------------------------------------------
  logger.write("Loaded all config stuff, starting self play");
  if(!logger.isLoggingToStdout())
    cout << "Loaded all config stuff, starting self play" << endl;

  //Time the whole self-play run for reporting overall computational throughput.
  ClockTimer selfplayTimer;
#endif

  installGameSignalHandlers();

#ifdef KATAHEX
  const int expectedConcurrentEvals = baseParams.numThreads * numGameThreads;
#endif
  //Returns true if a new net was loaded.
  auto loadLatestNeuralNetIntoManager = [&](const string* lastNetName) -> bool {
    string modelName;
    string modelFile;
    string modelDir;
    time_t modelTime;
    bool foundModel = LoadModel::findLatestModel(modelsDir, logger, modelName, modelFile, modelDir, modelTime);

    //No new neural nets yet
    if(!foundModel || (lastNetName != NULL && *lastNetName == modelName))
      return false;
    if(modelName == "random" && lastNetName != NULL && *lastNetName != "random") {
      logger.write("WARNING: " + *lastNetName + " was the previous model, but now no model was found. Continuing with prev model instead of using random");
      return false;
    }

    //An older model can become the newest file again, such as when the newest model is removed. If it is still
    //loaded because games are still using it, switch back to it rather than loading it a second time.
    if(manager->makeLatestIfLoaded(modelName)) {
      logger.write("Switching back to already-loaded neural net " + modelName);
      return true;
    }

    logger.write("Found new neural net " + modelName);

    Rand rand;

    const bool defaultRequireExactNNLen = minBoardXSizeUsed == maxBoardXSizeUsed && minBoardYSizeUsed == maxBoardYSizeUsed;
    string modelOutputDir = outputDir + "/" + modelName;
    string sgfOutputDir = modelOutputDir + "/sgfs";
    string tdataOutputDir = modelOutputDir + "/tdata";

#ifdef KATAHEX
    unique_ptr<NNEvaluator> nnEval(Setup::initializeNNEvaluator(
      modelName,modelFile,cfg,logger,rand,expectedConcurrentEvals,
      Setup::loadNNBufferConfig(cfg,maxBoardXSizeUsed,maxBoardYSizeUsed,defaultRequireExactNNLen),
      Setup::SETUP_FOR_OTHER
    ));
    logger.write("Loaded latest neural net " + modelName + " from: " + modelFile);

#endif
    //Try repeatedly to make directories, in case the filesystem is unhappy with us as we try to make the same dirs as another process.
    //Wait a random amount of time in between each failure.
    int maxTries = 5;
    for(int i = 0; i<maxTries; i++) {
      bool success = false;
      try {
        MakeDir::make(modelOutputDir);
        MakeDir::make(sgfOutputDir);
        MakeDir::make(tdataOutputDir);
        success = true;
      }
      catch(const StringError& e) {
        logger.write(string("WARNING, error making directories, trying again shortly: ") + e.what());
        success = false;
      }

      if(success)
        break;
      else {
        if(i == maxTries-1) {
          logger.write("ERROR: Could not make selfplay model directories, is something wrong with the filesystem?");
          //Just give up and wait for the next model.
          return false;
        }
        double sleepTime = 10.0 + rand.nextDouble() * 30.0;
        ClockTimer sleepTimer;
        while(sleepTimer.getSeconds() < sleepTime && !shouldStop.load())
          std::this_thread::sleep_for(std::chrono::duration<double>(0.5));
        if(shouldStop.load())
          return false;
        continue;
      }
    }

#ifndef KATAHEX
    const int expectedConcurrentEvals = cfg.getInt("numSearchThreads") * numGameThreads;
    const bool disableFP16 = false;
    const string expectedSha256 = "";

    NNEvaluator* nnEval = Setup::initializeNNEvaluator(
      modelName,modelFile,expectedSha256,cfg,logger,rand,expectedConcurrentEvals,
      maxBoardXSizeUsed,maxBoardYSizeUsed,Setup::MaxBatchSizeRequest::requireFromConfig(),defaultRequireExactNNLen,disableFP16,
      Setup::SETUP_FOR_OTHER
    );
    logger.write("Loaded latest neural net " + modelName + " from: " + modelFile);
    Setup::checkNNBufferFitsBoardSize(nnEval, maxBoardXSizeUsed, maxBoardYSizeUsed);
#endif

    {
      string cfgPathPrefix = modelOutputDir + "/" + "selfplay-" + Global::uint64ToHexString(rand.nextUInt64());
      ofstream out;
      FileUtils::open(out,cfgPathPrefix + ".cfg");
#ifdef KATAHEX
      cfg.writeConfig(out);
      out.close();
#else
      out << cfg.getContents();
      out.close();
      if(!overrideConfigArgs.empty())
        KataGoCommandLine::writeOverrideConfigArgsFile(cfgPathPrefix + ".overrides.txt", overrideConfigArgs);
#endif
    }

#ifdef KATAHEX
    TrainingDataWriter* tdataWriter = new TrainingDataWriter(
      tdataOutputDir, maxRowsPerTrainFile, firstFileRandMinProp, dataBoardLen, dataBoardLen, Global::uint64ToHexString(rand.nextUInt64()));
#else
    //Note that this inputsVersion passed here is NOT necessarily the same as the one used in the neural net self play, it
    //simply controls the input feature version for the written data
    TrainingDataWriter* tdataWriter = new TrainingDataWriter(
      tdataOutputDir, inputsVersion, maxRowsPerTrainFile, firstFileRandMinProp, dataBoardLen, dataBoardLen, Global::uint64ToHexString(rand.nextUInt64()));
#endif
    ofstream* sgfOut = NULL;
    if(sgfOutputDir.length() > 0) {
      sgfOut = new ofstream();
      FileUtils::open(*sgfOut, sgfOutputDir + "/" + Global::uint64ToHexString(rand.nextUInt64()) + ".sgfs");
    }

    logger.write("Model loading loop thread loaded new neural net " + nnEval->getModelName());
#ifdef KATAHEX
    manager->loadModelAndStartDataWriting(nnEval.release(), tdataWriter, sgfOut);
#else
    manager->loadModelAndStartDataWriting(nnEval, tdataWriter, sgfOut);
#endif
    return true;
  };

  //Initialize the initial neural net
  {
    bool success = loadLatestNeuralNetIntoManager(NULL);
    if(!success && shouldStop.load())
      throw StringError("Stopped by a signal before the initial neural net was loaded");
    if(!success)
      throw StringError("Either could not load latest neural net or access/write appropriate directories");
  }

  //Check for unused config keys
  cfg.warnUnusedKeys(cerr,&logger);

#ifdef KATAHEX
  logger.write("Loaded all config stuff, starting self play");
  if(!logger.isLoggingToStdout())
    cout << "Loaded all config stuff, starting self play" << endl;

  //Only game assignment observes a drain. Searches continue to use the immediate stop flag.
  std::mutex gameStartMutex;
  int64_t numGamesStarted = 0;
  bool drainRequested = false;
  auto tryStartGame = [&]() {
    std::lock_guard<std::mutex> lock(gameStartMutex);
    if(shouldStop.load() || drainRequested || numGamesStarted >= maxGamesTotal)
      return false;
    if(!drainFile.empty() && FileUtils::exists(drainFile)) {
      drainRequested = true;
      logger.write("Drain requested, finishing active games");
      return false;
    }
    numGamesStarted++;
    return true;
  };
#else
  //Shared across all game loop threads
  std::atomic<int64_t> numGamesStarted(0);
  ForkData* forkData = new ForkData();
#endif
  std::atomic<int64_t> numGamesFinished(0);
  auto gameLoop = [&](int threadIdx) {
    auto shouldStopFunc = []() noexcept {
      return shouldStop.load();
    };
    WaitableFlag* shouldPause = nullptr;

#ifdef KATAHEX
    Logger* modelLogger = threadIdx % 20 == 0 ? &logger : nullptr;
#else
    Logger* modelLogger = &logger;
#endif
    string prevModelName;
    Rand thisLoopSeedRand;
#ifdef KATAHEX
    while(tryStartGame()) {
#else
    while(true) {
      if(shouldStop.load())
        break;
#endif
      NNEvaluator* nnEval = manager->acquireLatest();
      testAssert(nnEval != NULL);

      if(prevModelName != nnEval->getModelName()) {
        prevModelName = nnEval->getModelName();
        if(modelLogger != nullptr)
          modelLogger->write("Game loop thread " + Global::intToString(threadIdx) + " starting game on new neural net: " + prevModelName);
      }

      //Callback that runGame will call periodically to ask us if we have a new neural net
      std::function<NNEvaluator*()> checkForNewNNEval = [&manager,&nnEval,&prevModelName,modelLogger,&threadIdx]() -> NNEvaluator* {
        NNEvaluator* newNNEval = manager->acquireLatest();
        testAssert(newNNEval != NULL);
        if(newNNEval == nnEval) {
          manager->release(newNNEval);
          return NULL;
        }
        manager->release(nnEval);

        nnEval = newNNEval;
        prevModelName = nnEval->getModelName();
        if(modelLogger != nullptr)
          modelLogger->write("Game loop thread " + Global::intToString(threadIdx) + " changing midgame to new neural net: " + prevModelName);
        return nnEval;
      };

      FinishedGameData* gameData = NULL;

#ifndef KATAHEX
      int64_t gameIdx = numGamesStarted.fetch_add(1,std::memory_order_acq_rel);
      if(gameIdx < maxGamesTotal)
#endif
      {
        manager->countOneGameStarted(nnEval);
        MatchPairer::BotSpec botSpecB;
        botSpecB.botIdx = 0;
        botSpecB.botName = nnEval->getModelName();
        botSpecB.nnEval = nnEval;
        botSpecB.baseParams = baseParams;
        MatchPairer::BotSpec botSpecW = botSpecB;

        string seed = gameSeedBase + ":" + Global::uint64ToHexString(thisLoopSeedRand.nextUInt64());
        gameData = gameRunner->runGame(
#ifdef KATAHEX
          seed, botSpecB, botSpecW, NULL, logger,
#else
          seed, botSpecB, botSpecW, forkData, NULL, logger,
#endif
          shouldStopFunc,
          shouldPause,
          (switchNetsMidGame ? checkForNewNNEval : nullptr),
          nullptr,
          nullptr
        );
      }

      //NULL gamedata will happen when the game is interrupted by shouldStop, which means we should also stop.
      //Or when we run out of total games.
      const bool shouldContinue = gameData != NULL;
      //Note that if we've gotten a newNNEval, we're actually pushing the game as data for the new one, rather than the old one!
      if(shouldContinue) {
#ifdef KATAHEX
        manager->enqueueDataToWrite(nnEval,gameData);
        numGamesFinished.fetch_add(1,std::memory_order_relaxed);
#else
        numGamesFinished.fetch_add(1,std::memory_order_acq_rel);
        manager->enqueueDataToWrite(nnEval,gameData);
#endif
      }

      manager->release(nnEval);

      if(!shouldContinue)
        break;
    }

    if(modelLogger != nullptr)
      modelLogger->write("Game loop thread " + Global::intToString(threadIdx) + " terminating");
  };
  auto gameLoopProtected = [&logger,&gameLoop](int threadIdx) {
    Logger::logThreadUncaught("game loop", &logger, [&](){ gameLoop(threadIdx); });
  };

  //Looping thread for polling for new neural nets and loading them in
  std::mutex modelLoadMutex;
  std::condition_variable modelLoadSleepVar;
  auto modelLoadLoop = [&modelLoadMutex,&modelLoadSleepVar,&logger,&manager,&loadLatestNeuralNetIntoManager]() {
    logger.write("Model loading loop thread starting");

    while(true) {
      if(shouldStop.load())
        break;
      string lastNetName = manager->getLatestModelName();
      bool success = loadLatestNeuralNetIntoManager(&lastNetName);
      (void)success;

      if(shouldStop.load())
        break;

      //Sleep for a while and then re-poll
      std::unique_lock<std::mutex> lock(modelLoadMutex);
      modelLoadSleepVar.wait_for(lock, std::chrono::seconds(20), [](){return shouldStop.load();});
    }

    logger.write("Model loading loop thread terminating");
  };
  auto modelLoadLoopProtected = [&logger,&modelLoadLoop]() {
    Logger::logThreadUncaught("model load loop", &logger, modelLoadLoop);
  };

  vector<std::thread> threads;
  threads.reserve(numGameThreads);
  for(int i = 0; i<numGameThreads; i++) {
    threads.emplace_back(gameLoopProtected,i);
  }
  std::thread modelLoadLoopThread(modelLoadLoopProtected);

  //Wait for all game threads to stop
  for(int i = 0; i<threads.size(); i++)
    threads[i].join();

  //If by now somehow shouldStop is not true, set it to be true since all game threads are toast
  shouldStop.store(true);

  //Wake up the model loading thread rather than waiting for it to wake up on its own, and
  //wait for it to die.
  {
    //Lock so that we don't race where we notify the loading thread to wake when it's still in
    //its own critical section but not yet slept, and to ensure the two agree on shouldStop.
    std::lock_guard<std::mutex> lock(modelLoadMutex);
    modelLoadSleepVar.notify_all();
  }
  modelLoadLoopThread.join();

  //At this point, nothing else except possibly data write loops are running, within the selfplay manager.
  delete manager;

#ifdef KATAHEX
  delete gameRunner;

  if(!resultFile.empty()) {
    //A request can arrive after workers exhaust the quota, while the writer is still flushing.
    const bool drained = sigReceived.load() || drainRequested || (!drainFile.empty() && FileUtils::exists(drainFile));
    const string temporary = resultFile + ".tmp";
    ofstream result;
    FileUtils::open(result,temporary);
    result << "{\"completed\":" << numGamesFinished.load() << ",\"drained\":" << (drained ? "true" : "false") << "}\n";
    result.close();
    if(!result)
      throw IOError("Could not write selfplay result to " + temporary);
    FileUtils::rename(temporary,resultFile);
  }
#else
  //Overall self-play totals (per-model NN/data/moves breakdowns are logged above by the manager).
  logger.write("Total games: " + Global::int64ToString(numGamesFinished.load(std::memory_order_relaxed)));
  logger.write("Total selfplay runtime (seconds): " + Global::doubleToString(selfplayTimer.getSeconds()));

  //Delete and clean up everything else
  NeuralNet::globalCleanup();
  delete forkData;
  delete gameRunner;
  ScoreValue::freeTables();
#endif

  if(sigReceived.load())
    logger.write("Exited cleanly after signal");
  logger.write("All cleaned up, quitting");
  return 0;
}
