#include "../core/global.h"
#include "../core/fileutils.h"
#include "../core/makedir.h"
#include "../core/config_parser.h"
#include "../core/timer.h"
#include "../dataio/sgf.h"
#include "../search/asyncbot.h"
#include "../search/patternbonustable.h"
#include "../program/setup.h"
#include "../program/play.h"
#include "../command/commandline.h"
#include "../core/test.h"
#ifdef KATAHEX
#include "../external/nlohmann_json/json.hpp"
#endif
#include "../main.h"

#include "../command/gamecommand.h"

using namespace std;

int MainCmds::match(const vector<string>& args) {
  Board::initHash();
#ifndef KATAHEX
  ScoreValue::initTables();
#endif
  Rand seedRand;

  ConfigParser cfg;
  string logFile;
  string sgfOutputDir;
  try {
    KataGoCommandLine cmd("Play different nets against each other with different search settings in a match or tournament.");
    cmd.addConfigFileArg("","match_example.cfg");

    TCLAP::ValueArg<string> logFileArg("","log-file","Log file to output to",false,string(),"FILE");
    TCLAP::ValueArg<string> sgfOutputDirArg("","sgf-output-dir","Dir to output sgf files",false,string(),"DIR");

    cmd.add(logFileArg);
    cmd.add(sgfOutputDirArg);

    cmd.setShortUsageArgLimit();
    cmd.addOverrideConfigArg();

    cmd.parseArgs(args);

    logFile = logFileArg.getValue();
    sgfOutputDir = sgfOutputDirArg.getValue();

    cmd.getConfig(cfg);
  }
  catch (TCLAP::ArgException &e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }

  Logger logger(&cfg);
  logger.addFile(logFile);

  logger.write("Match Engine starting...");
  logger.write(string("Git revision: ") + Version::getGitRevision());

  //Load per-bot search config, first, which also tells us how many bots we're running
  vector<SearchParams> paramss = Setup::loadParams(cfg,Setup::SETUP_FOR_MATCH);
  assert(paramss.size() > 0);
  int numBots = (int)paramss.size();

  //Resolve the games first, so only bots that actually play need an evaluator.
  vector<bool> botIsUsed(numBots);
  vector<pair<int,int>> matchupsPerRound;
#ifdef KATAHEX
  std::atomic<size_t> nextScheduledGame(0);
  // Each JSON line assigns an opening and both bots to a stable output filename.
  struct ScheduledGame {
    string id;
    int black, white;
    Sgf::PositionSample position;
  };
  vector<ScheduledGame> schedule;
  const bool scheduled = cfg.contains("matchScheduleFile");
  if(scheduled) {
    ifstream input;
    FileUtils::open(input,cfg.getString("matchScheduleFile"));
    string line;
    while(getline(input,line)) {
      auto job = nlohmann::json::parse(line);
      const int black = job.at("black").get<int>();
      const int white = job.at("white").get<int>();
      botIsUsed.at(black) = botIsUsed.at(white) = true;
      schedule.push_back({job.at("id").get<string>(),black,white,
                         Sgf::PositionSample::ofJsonLine(job.at("position").dump())});
    }
    cfg.markKeyUsed("numGamesTotal");
    cfg.markKeyUsed("logGamesEvery");
  }
#else
  constexpr bool scheduled = false;
#endif
  if(!scheduled) {
    // Only generated pairs are filtered by includeBots and secondaryBots.
    vector<bool> includeBot(numBots,true);
    if(cfg.contains("includeBots")) {
      vector<int> includeBotIdxs = cfg.getInts("includeBots",0,Setup::MAX_BOT_PARAMS_FROM_CFG);
#ifndef KATAHEX
      for(int i = 0; i<includeBotIdxs.size(); i++)
        if(includeBotIdxs[i] < 0 || includeBotIdxs[i] >= numBots)
          throw StringError("includeBots value " + Global::intToString(includeBotIdxs[i]) + " is out of range, numBots is " + Global::intToString(numBots));
#endif
      for(int i = 0; i<numBots; i++)
        includeBot[i] = contains(includeBotIdxs,i);
    }

    std::vector<int> secondaryBotIdxs;
    if(cfg.contains("secondaryBots"))
      secondaryBotIdxs = cfg.getInts("secondaryBots",0,Setup::MAX_BOT_PARAMS_FROM_CFG);
#ifdef KATAHEX
    if(numBots == 1 && includeBot[0])
      matchupsPerRound.emplace_back(0,0);
#else
    for(int i = 0; i<secondaryBotIdxs.size(); i++)
      if(secondaryBotIdxs[i] < 0 || secondaryBotIdxs[i] >= numBots)
        throw StringError("secondaryBots value " + Global::intToString(secondaryBotIdxs[i]) + " is out of range, numBots is " + Global::intToString(numBots));
#endif

    for(int i = 0; i<numBots; i++) {
      if(!includeBot[i])
        continue;
      for(int j = i+1; j<numBots; j++) {
        if(includeBot[j] && !(contains(secondaryBotIdxs,i) && contains(secondaryBotIdxs,j))) {
          // The game pairer adds the reverse matchup when shuffling each round.
          matchupsPerRound.emplace_back(i,j);
#ifndef KATAHEX
          matchupsPerRound.emplace_back(j,i);
#endif
        }
      }
    }

    if(cfg.contains("extraPairs")) {
      for(const auto& pair: cfg.getNonNegativeIntDashedPairs("extraPairs",0,numBots-1)) {
        matchupsPerRound.push_back(pair);
#ifndef KATAHEX
        if(!cfg.contains("extraPairsAreOneSidedBW") || !cfg.getBool("extraPairsAreOneSidedBW"))
          matchupsPerRound.emplace_back(pair.second,pair.first);
#endif
      }
    }
  }

  //Load the names of the bots and which model each bot is using
  vector<string> nnModelFilesByBot(numBots);
  vector<string> botNames(numBots);
  for(int i = 0; i<numBots; i++) {
    string idxStr = Global::intToString(i);

    if(cfg.contains("botName"+idxStr))
      botNames[i] = cfg.getString("botName"+idxStr);
    else if(numBots == 1)
      botNames[i] = cfg.getString("botName");
    else
      throw StringError("If more than one bot, must specify botName0, botName1,... individually");

    if(cfg.contains("nnModelFile"+idxStr))
      nnModelFilesByBot[i] = cfg.getString("nnModelFile"+idxStr);
    else
      nnModelFilesByBot[i] = cfg.getString("nnModelFile");
  }

  for(const std::pair<int,int>& pair : matchupsPerRound) {
    botIsUsed[pair.first] = true;
    botIsUsed[pair.second] = true;
  }

#ifndef KATAHEX
  //Logs, stats, and sgfs identify bots by name, so the bots that play must have distinct names.
  {
    std::map<string,int> botIdxByName;
    for(int i = 0; i<numBots; i++) {
      if(!botIsUsed[i])
        continue;
      auto iter = botIdxByName.find(botNames[i]);
      if(iter != botIdxByName.end())
        throw StringError(
          "Bots " + Global::intToString(iter->second) + " and " + Global::intToString(i) + " both have the name '" + botNames[i] +
          "', but bots that play must have distinct names"
        );
      botIdxByName[botNames[i]] = i;
    }
  }

#endif
  //Load match runner settings
  int numGameThreads = cfg.getInt("numGameThreads",1,16384);
  const string gameSeedBase = Global::uint64ToHexString(seedRand.nextUInt64());

  //Size the evaluator for the busiest concurrent games.
  int maxBotThreads = 0;
  for(int i = 0; i<numBots; i++) {
#ifdef KATAHEX
    if(!botIsUsed[i])
      continue;
#endif
    maxBotThreads = std::max(maxBotThreads,paramss[i].numThreads);
  }
  const int expectedConcurrentEvals = maxBotThreads * numGameThreads;

  //Initialize object for randomizing game settings and running games
  PlaySettings playSettings = PlaySettings::loadForMatch(cfg);
  GameRunner* gameRunner = new GameRunner(cfg, playSettings, logger);
  const int minBoardXSizeUsed = gameRunner->getGameInitializer()->getMinBoardXSize();
  const int minBoardYSizeUsed = gameRunner->getGameInitializer()->getMinBoardYSize();
  const int maxBoardXSizeUsed = gameRunner->getGameInitializer()->getMaxBoardXSize();
  const int maxBoardYSizeUsed = gameRunner->getGameInitializer()->getMaxBoardYSize();

#ifdef KATAHEX
  //Load models
  const bool defaultRequireExactNNLen = minBoardXSizeUsed == maxBoardXSizeUsed && minBoardYSizeUsed == maxBoardYSizeUsed;

  //Model settings use the original bot index. Shared files use the first active bot's settings.
  map<string,unique_ptr<NNEvaluator>> nnEvals;
  vector<NNEvaluator*> nnEvalsByBot(numBots);
  for(int i = 0; i<numBots; i++) {
    if(!botIsUsed[i])
      continue;
    const string& file = nnModelFilesByBot[i];
    auto& eval = nnEvals[file];
    if(!eval) {
      eval.reset(Setup::initializeNNEvaluator(
        file,file,cfg,logger,seedRand,expectedConcurrentEvals,
        Setup::loadNNBufferConfig(cfg,maxBoardXSizeUsed,maxBoardYSizeUsed,defaultRequireExactNNLen,i),
        Setup::SETUP_FOR_MATCH
      ));
    }
    nnEvalsByBot[i] = eval.get();
  }
  logger.write("Loaded neural nets");
#else
  //Initialize neural net inference engine globals, and load models
  Setup::initializeSession(cfg);
  //Bots that play no games get an empty model file so that their model is not loaded.
  vector<string> nnModelFilesForUsedBots(numBots);
  for(int i = 0; i<numBots; i++) {
    if(botIsUsed[i])
      nnModelFilesForUsedBots[i] = nnModelFilesByBot[i];
  }
  const bool defaultRequireExactNNLen = minBoardXSizeUsed == maxBoardXSizeUsed && minBoardYSizeUsed == maxBoardYSizeUsed;
  const bool disableFP16 = false;
  const vector<string> expectedSha256s;
  Setup::LoadedNNEvaluators nnEvals = Setup::initializeNNEvaluators(
    nnModelFilesForUsedBots,nnModelFilesForUsedBots,expectedSha256s,cfg,logger,seedRand,expectedConcurrentEvals,
    maxBoardXSizeUsed,maxBoardYSizeUsed,Setup::MaxBatchSizeRequest::requireFromConfig(),defaultRequireExactNNLen,disableFP16,
    Setup::SETUP_FOR_MATCH
  );
  logger.write("Loaded neural net");
  for(const NNEvaluator* nnEval: nnEvals.distinct)
    Setup::checkNNBufferFitsBoardSize(nnEval, maxBoardXSizeUsed, maxBoardYSizeUsed);

  vector<NNEvaluator*> nnEvalsByBot = nnEvals.byIdx;
#endif

  std::vector<std::unique_ptr<PatternBonusTable>> patternBonusTables = Setup::loadAvoidSgfPatternBonusTables(cfg,logger);
  testAssert(patternBonusTables.size() == numBots);

  //Initialize object for randomly pairing bots
  unique_ptr<MatchPairer> matchPairer;
  if(!scheduled) {
    int64_t numGamesTotal = cfg.getInt64("numGamesTotal",1,((int64_t)1) << 62);
    matchPairer = make_unique<MatchPairer>(cfg,numBots,botNames,nnEvalsByBot,paramss,matchupsPerRound,numGamesTotal);
  }

  //Check for unused config keys
  cfg.warnUnusedKeys(cerr,&logger);
#ifndef KATAHEX
  for(int i = 0; i<numBots; i++) {
    if(!botIsUsed[i])
      continue;
    Setup::maybeWarnHumanSLParams(paramss[i],nnEvalsByBot[i],NULL,cerr,&logger);
  }
#endif

  //Done loading!
  //------------------------------------------------------------------------------------
  logger.write("Loaded all config stuff, starting matches");
  if(!logger.isLoggingToStdout())
    cout << "Loaded all config stuff, starting matches" << endl;

  if(sgfOutputDir != string())
    MakeDir::make(sgfOutputDir);

  installGameSignalHandlers();


  std::mutex statsMutex;
  int64_t gameCount = 0;
  std::map<string,double> timeUsedByBotMap;
  std::map<string,double> movesByBotMap;

  auto runMatchLoop = [
#ifdef KATAHEX
    &schedule, &nextScheduledGame, scheduled, &botNames, &nnEvalsByBot, &paramss,
#endif
    &gameRunner,&matchPairer,&sgfOutputDir,&logger,&gameSeedBase,&patternBonusTables,
    &statsMutex, &gameCount, &timeUsedByBotMap, &movesByBotMap
  ](
    uint64_t threadHash
  ) {
    ofstream* sgfOut = NULL;
    if(!sgfOutputDir.empty() && matchPairer != nullptr) {
      sgfOut = new ofstream();
      FileUtils::open(*sgfOut, sgfOutputDir + "/" + Global::uint64ToHexString(threadHash) + ".sgfs");
    }
    auto shouldStopFunc = []() noexcept {
      return shouldStop.load();
    };
    WaitableFlag* shouldPause = nullptr;

    Rand thisLoopSeedRand;
    while(true) {
      if(shouldStop.load())
        break;

      FinishedGameData* gameData = NULL;

      MatchPairer::BotSpec botSpecB;
      MatchPairer::BotSpec botSpecW;
#ifdef KATAHEX
      const ScheduledGame* job = nullptr;
      bool haveGame;
      if(scheduled) {
        size_t index = nextScheduledGame.fetch_add(1);
        haveGame = index < schedule.size();
        if(haveGame) {
          job = &schedule[index];
          auto spec = [&](int bot) {
            return MatchPairer::BotSpec{bot,botNames[bot],nnEvalsByBot[bot],paramss[bot]};
          };
          botSpecB = spec(job->black);
          botSpecW = spec(job->white);
        }
      }
      else
        haveGame = matchPairer->getMatchup(botSpecB, botSpecW, logger);
#else
      bool haveGame = matchPairer->getMatchup(botSpecB, botSpecW, logger);
#endif
      if(haveGame) {
        string seed = gameSeedBase + ":" + Global::uint64ToHexString(thisLoopSeedRand.nextUInt64());
        std::function<void(const MatchPairer::BotSpec&, Search*)> afterInitialization = [&patternBonusTables](const MatchPairer::BotSpec& spec, Search* search) {
          assert(spec.botIdx < patternBonusTables.size());
          search->setCopyOfExternalPatternBonusTable(patternBonusTables[spec.botIdx]);
        };
        gameData = gameRunner->runGame(
#ifdef KATAHEX
          seed, botSpecB, botSpecW, job == nullptr ? nullptr : &job->position, logger,
#else
          seed, botSpecB, botSpecW, NULL, NULL, logger,
#endif
          shouldStopFunc, shouldPause, nullptr, afterInitialization, nullptr
        );
      }

      bool shouldContinue = gameData != NULL;
      if(gameData != NULL) {
#ifdef KATAHEX
        if(job != nullptr && !shouldStop.load() && sgfOutputDir.length() > 0) {
          string path = sgfOutputDir + "/" + job->id + ".sgf";
          ofstream out;
          FileUtils::open(out,path + ".tmp");
          WriteSgf::writeSgf(out,gameData->bName,gameData->wName,gameData->endHist,gameData,false,true);
          out << endl;
          out.close();
          if(!out)
            throw IOError("Could not write " + path + ".tmp");
          // A completed filename is the runner's checkpoint; partial writes stay temporary.
          FileUtils::rename(path + ".tmp",path);
        }
#endif
        if(sgfOut != NULL) {
          WriteSgf::writeSgf(*sgfOut,gameData->bName,gameData->wName,gameData->endHist,gameData,false,true);
          (*sgfOut) << endl;
        }

        {
          std::lock_guard<std::mutex> lock(statsMutex);
          gameCount += 1;
          timeUsedByBotMap[gameData->bName] += gameData->bTimeUsed;
          timeUsedByBotMap[gameData->wName] += gameData->wTimeUsed;
          movesByBotMap[gameData->bName] += (double)gameData->bMoveCount;
          movesByBotMap[gameData->wName] += (double)gameData->wMoveCount;

          int64_t x = gameCount;
          while(x % 2 == 0 && x > 1) x /= 2;
          if(x == 1 || x == 3 || x == 5) {
            for(auto& pair : timeUsedByBotMap) {
              logger.write(
                "Avg move time used by " + pair.first + " " +
                Global::doubleToString(pair.second / movesByBotMap[pair.first]) + " " +
                Global::doubleToString(movesByBotMap[pair.first]) + " moves"
              );
            }
          }
        }

        delete gameData;
      }

      if(shouldStop.load())
        break;
      if(!shouldContinue)
        break;
    }
    if(sgfOut != NULL) {
      sgfOut->close();
      delete sgfOut;
    }
    logger.write("Match loop thread terminating");
  };
  auto runMatchLoopProtected = [&logger,&runMatchLoop](uint64_t threadHash) {
    Logger::logThreadUncaught("match loop", &logger, [&](){ runMatchLoop(threadHash); });
  };


  Rand hashRand;
  vector<std::thread> threads;
  threads.reserve(numGameThreads);
  for(int i = 0; i<numGameThreads; i++) {
    threads.emplace_back(runMatchLoopProtected, hashRand.nextUInt64());
  }
  for(int i = 0; i<threads.size(); i++)
    threads[i].join();

  matchPairer.reset();
  delete gameRunner;

  auto logFinalStats = [&logger](const NNEvaluator* eval) {
    logger.write(eval->getModelFileName());
    logger.write("NN rows: " + Global::int64ToString(eval->numRowsProcessed()));
    logger.write("NN batches: " + Global::int64ToString(eval->numBatchesProcessed()));
    logger.write("NN avg batch size: " + Global::doubleToString(eval->averageProcessedBatchSize()));
  };
  nnEvalsByBot.clear();
#ifdef KATAHEX
  for(const auto& entry: nnEvals)
    logFinalStats(entry.second.get());
  nnEvals.clear();
#else
  for(int i = 0; i<nnEvals.distinct.size(); i++) {
    if(nnEvals.distinct[i] != NULL) {
      logFinalStats(nnEvals.distinct[i]);
      delete nnEvals.distinct[i];
    }
  }
  NeuralNet::globalCleanup();
  ScoreValue::freeTables();
#endif

  if(sigReceived.load())
    logger.write("Exited cleanly after signal");
  logger.write("All cleaned up, quitting");
  return 0;
}
