#include "../core/global.h"
#include "../core/config_parser.h"
#include "../core/timer.h"
#include "../core/datetime.h"
#include "../core/makedir.h"
#include "../search/asyncbot.h"
#include "../search/patternbonustable.h"
#include "../program/setup.h"
#include "../program/playutils.h"
#include "../program/play.h"
#include "../command/analysisrequest.h"
#include "../command/commandline.h"
#include "../core/test.h"
#include "../main.h"

#include "../external/nlohmann_json/json.hpp"

using namespace std;
using json = nlohmann::json;

//Number of single-character insertions, deletions, or substitutions to turn one string into the other, ignoring case.
static int caseInsensitiveEditDistance(const string& a, const string& b) {
  string x = Global::toLower(a);
  string y = Global::toLower(b);
  vector<int> prev(y.size()+1);
  vector<int> cur(y.size()+1);
  for(size_t j = 0; j <= y.size(); j++)
    prev[j] = (int)j;
  for(size_t i = 1; i <= x.size(); i++) {
    cur[0] = (int)i;
    for(size_t j = 1; j <= y.size(); j++) {
      int substituteCost = prev[j-1] + (x[i-1] == y[j-1] ? 0 : 1);
      cur[j] = std::min(substituteCost, std::min(prev[j] + 1, cur[j-1] + 1));
    }
    std::swap(prev,cur);
  }
  return prev[y.size()];
}

int MainCmds::analysis(const vector<string>& args) {
  Board::initHash();
#ifndef KATAHEX
  ScoreValue::initTables();
#endif
  Rand seedRand;

  ConfigParser cfg;
  string modelFile;
#ifndef KATAHEX
  string humanModelFile;
#endif
  bool numAnalysisThreadsCmdlineSpecified;
  int numAnalysisThreadsCmdline;
  bool quitWithoutWaiting;

  KataGoCommandLine cmd("Run KataGo parallel JSON-based analysis engine.");
  try {
    cmd.addConfigFileArg("","analysis_example.cfg");
    cmd.addModelFileArg();
#ifndef KATAHEX
    cmd.addHumanModelFileArg();
#endif
    cmd.setShortUsageArgLimit();
    cmd.addOverrideConfigArg();

    TCLAP::ValueArg<int> numAnalysisThreadsArg("","analysis-threads","Analyze up to this many positions in parallel. Equivalent to numAnalysisThreads in the config.",false,0,"THREADS");
    TCLAP::SwitchArg quitWithoutWaitingArg("","quit-without-waiting","When stdin is closed, quit quickly without waiting for queued tasks");
    cmd.add(numAnalysisThreadsArg);
    cmd.add(quitWithoutWaitingArg);
    cmd.parseArgs(args);

    modelFile = cmd.getModelFile();
#ifndef KATAHEX
    humanModelFile = cmd.getHumanModelFile();
#endif
    numAnalysisThreadsCmdlineSpecified = numAnalysisThreadsArg.isSet();
    numAnalysisThreadsCmdline = numAnalysisThreadsArg.getValue();
    quitWithoutWaiting = quitWithoutWaitingArg.getValue();

    cmd.getConfig(cfg);
  }
  catch (TCLAP::ArgException &e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }
  cfg.applyAlias("numSearchThreadsPerAnalysisThread", "numSearchThreads");
#ifdef KATAHEX
  const BoardShape boardShape = Setup::loadBoardShape(cfg);
#endif

  if(cfg.contains("numAnalysisThreads") && numAnalysisThreadsCmdlineSpecified)
    throw StringError("When specifying numAnalysisThreads in the config (" + cfg.getFileName() + "), it is redundant and disallowed to also specify it via -analysis-threads");

  const int numAnalysisThreads = numAnalysisThreadsCmdlineSpecified ? numAnalysisThreadsCmdline : cfg.getInt("numAnalysisThreads",1,16384);
  if(numAnalysisThreads <= 0 || numAnalysisThreads > 16384)
    throw StringError("Invalid value for numAnalysisThreads: " + Global::intToString(numAnalysisThreads));

  const bool forDeterministicTesting =
    cfg.contains("forDeterministicTesting") ? cfg.getBool("forDeterministicTesting") : false;
  if(forDeterministicTesting)
    seedRand.init("forDeterministicTesting");

  const bool logToStdoutDefault = false;
  const bool logToStderrDefault = true;
  Logger logger(&cfg, logToStdoutDefault, logToStderrDefault);
  const bool logToStderr = logger.isLoggingToStderr();

  logger.write("Analysis Engine starting...");
  logger.write(Version::getKataGoVersionForHelp());
  if(!logToStderr) {
    cerr << Version::getKataGoVersionForHelp() << endl;
  }

  const bool logAllRequests = cfg.contains("logAllRequests") ? cfg.getBool("logAllRequests") : false;
  const bool logAllResponses = cfg.contains("logAllResponses") ? cfg.getBool("logAllResponses") : false;
  const bool logErrorsAndWarnings = cfg.contains("logErrorsAndWarnings") ? cfg.getBool("logErrorsAndWarnings") : true;
  const bool logSearchInfo = cfg.contains("logSearchInfo") ? cfg.getBool("logSearchInfo") : false;
#ifndef KATAHEX
  const PrintTreeOptions logSearchTreeOptions = Setup::loadLogSearchTreeOptions(cfg);
#endif

  const bool warnUnusedFields = cfg.contains("warnUnusedFields") ? cfg.getBool("warnUnusedFields") : true;

#ifdef KATAHEX
  auto loadParams = [](ConfigParser& config, SearchParams& params, Player& perspective, Player defaultPerspective) {
    params = Setup::loadSingleParams(config,Setup::SETUP_FOR_ANALYSIS);
    perspective = Setup::parseReportAnalysisWinrates(config,defaultPerspective);
  };
#else
  auto loadParams = [&humanModelFile](ConfigParser& config, SearchParams& params, Player& perspective, Player defaultPerspective) {
    bool hasHumanModel = humanModelFile != "";
    params = Setup::loadSingleParams(config,Setup::SETUP_FOR_ANALYSIS,hasHumanModel);
    perspective = Setup::parseReportAnalysisWinrates(config,defaultPerspective);
    //Set a default for conservativePass that differs from matches or selfplay
    if(!config.contains("conservativePass"))
      params.conservativePass = true;
  };
#endif

  SearchParams defaultParams;
  Player defaultPerspective;
  loadParams(cfg, defaultParams, defaultPerspective, C_EMPTY);

  std::unique_ptr<PatternBonusTable> patternBonusTable = nullptr;
  {
    std::vector<std::unique_ptr<PatternBonusTable>> tables = Setup::loadAvoidSgfPatternBonusTables(cfg,logger);
    testAssert(tables.size() == 1);
    patternBonusTable = std::move(tables[0]);
  }

#ifdef KATAHEX
  const int analysisPVLen = cfg.contains("analysisPVLen") ? cfg.getInt("analysisPVLen",1,100) : 15;
#else
  const int analysisPVLen = cfg.contains("analysisPVLen") ? cfg.getInt("analysisPVLen",1,1000) : 15;
  const bool assumeMultipleStartingBlackMovesAreHandicap =
    cfg.contains("assumeMultipleStartingBlackMovesAreHandicap") ? cfg.getBool("assumeMultipleStartingBlackMovesAreHandicap") : true;
  const bool preventEncore = cfg.contains("preventCleanupPhase") ? cfg.getBool("preventCleanupPhase") : true;
#endif

  NNEvaluator* nnEval = NULL;
#ifndef KATAHEX
  NNEvaluator* humanEval = NULL;
#endif
  {
#ifndef KATAHEX
    Setup::initializeSession(cfg);
#endif
    const int expectedConcurrentEvals = numAnalysisThreads * defaultParams.numThreads;
    const bool defaultRequireExactNNLen = false;
#ifdef KATAHEX
    nnEval = Setup::initializeNNEvaluator(
      modelFile,modelFile,cfg,logger,seedRand,expectedConcurrentEvals,
      Setup::loadNNBufferConfig(cfg,NNPos::MAX_BOARD_LEN,NNPos::MAX_BOARD_LEN,defaultRequireExactNNLen),
      Setup::SETUP_FOR_ANALYSIS
    );
#else
    const bool disableFP16 = false;
    const string expectedSha256 = "";
    nnEval = Setup::initializeNNEvaluator(
      modelFile,modelFile,expectedSha256,cfg,logger,seedRand,expectedConcurrentEvals,
      NNPos::MAX_BOARD_LEN,NNPos::MAX_BOARD_LEN,Setup::MaxBatchSizeRequest::requireFromConfig(),defaultRequireExactNNLen,disableFP16,
      Setup::SETUP_FOR_ANALYSIS
    );
    if(humanModelFile != "") {
      humanEval = Setup::initializeNNEvaluator(
        humanModelFile,humanModelFile,expectedSha256,cfg,logger,seedRand,expectedConcurrentEvals,
        NNPos::MAX_BOARD_LEN,NNPos::MAX_BOARD_LEN,Setup::MaxBatchSizeRequest::requireFromConfig(),defaultRequireExactNNLen,disableFP16,
        Setup::SETUP_FOR_ANALYSIS
      );
      if(!humanEval->requiresSGFMetadata()) {
        string warning;
        warning += "WARNING: Human model was not trained from SGF metadata to vary by rank! Did you pass the wrong model for -human-model?\n";
        logger.write(warning);
        if(!logToStderr)
          cerr << warning << endl;
      }
    }
#endif
  }

#ifndef USE_EIGEN_BACKEND
  {
    int nnMaxBatchSizeTotal = nnEval->getNumGpus() * nnEval->getMaxBatchSize();
    int numThreadsTotal = defaultParams.numThreads * numAnalysisThreads;
    if(nnMaxBatchSizeTotal * 1.5 <= numThreadsTotal) {
      logger.write(
        Global::strprintf(
          "Note: nnMaxBatchSize * number of GPUs (%d) is smaller than numSearchThreads * numAnalysisThreads (%d)",
          nnMaxBatchSizeTotal, numThreadsTotal
        )
      );
      logger.write("The number of simultaneous threads that might query the GPU could be larger than the batch size that the GPU will handle at once.");
      logger.write("It may improve performance to increase nnMaxBatchSize, unless you are constrained on GPU memory.");
    }
  }
#endif

  //Check for unused config keys
  cfg.warnUnusedKeys(cerr,&logger);
#ifndef KATAHEX
  Setup::maybeWarnHumanSLParams(defaultParams,nnEval,humanEval,cerr,&logger);
#endif

  logger.write("Loaded config "+ cfg.getFileName());
  logger.write("Loaded model "+ modelFile);
  cmd.logOverrides(logger);

#ifndef KATAHEX
  if(humanModelFile != "" && !cfg.contains("humanSLProfile") && humanEval->requiresSGFMetadata()) {
    logger.write("Warning: Provided -human-model but humanSLProfile is not yet set. The human SL model will only be used on queries that provide humanSLProfile in overrideSettings.");
    if(!logger.isLoggingToStderr())
      cerr << "Warning: Provided -human-model but humanSLProfile is not yet set. The human SL model will only be used on queries that provide humanSLProfile in overrideSettings." << endl;
  }

  //Expected possible keys for queries
  const std::set<std::string> expectedKeys = {
    "id",
    "action",
    "terminateId",
    "turnNumbers",
    "boardXSize",
    "boardYSize",
    "initialStones",
    "moves",
    "initialPlayer",
    "analyzeTurns",
    "priorities",
    "rules",
    "komi",
    "whiteHandicapBonus",
    "overrideSettings",
    "maxVisits",
    "analysisPVLen",
    "rootFpuReductionMax",
    "rootPolicyTemperature",
    "includeMovesOwnership",
    "includeMovesOwnershipStdev",
    "includeOwnership",
    "includeOwnershipStdev",
    "includePolicy",
    "includePVVisits",
    "includeNoResultValue",
    "reportDuringSearchEvery",
    "firstReportDuringSearchAfter",
    "priority",
    "allowMoves",
    "avoidMoves",
    "focusMoves",
    "focusWeights",
    "focusProb",
    "targetId"
  };
#endif
  //Fields of the special actions that apply to every matching query unless an optional field narrows them down.
  //For these, a field whose name is a likely typo of one of the action's own fields is an error, since otherwise
  //the action could terminate or change far more than intended. Other extra fields are allowed and echoed back.
  const std::map<std::string,std::set<std::string>> broadActionKeys = {
    {"terminate", {"terminateId","turnNumbers"}},
    {"terminate_all", {"turnNumbers"}},
    {"set_focus", {"targetId","turnNumbers","focusMoves","focusWeights","focusProb"}},
  };

  ThreadSafeQueue<string*> toWriteQueue;
  auto writeLoop = [&toWriteQueue]() {
    while(true) {
      string* message;
      bool suc = toWriteQueue.waitPop(message);
      if(!suc)
        break;
      cout << *message << endl;
      delete message;
    }
  };

  auto pushToWrite = [&toWriteQueue,&logAllResponses,&logger](string* s) {
    //Log on the thread that produced the response, rather than on the write thread, so that the log order
    //of a response relative to the request or error that produced it does not depend on thread timing.
    if(logAllResponses)
      logger.write("Response: " + *s);
    bool suc = toWriteQueue.forcePush(s);
    if(!suc)
      delete s;
  };

  ThreadSafePriorityQueue<std::pair<int64_t,int64_t>, AnalyzeRequest*> toAnalyzeQueue;
  int64_t numRequestsSoFar = 0; // Used as tie breaker for requests with same priority
  int64_t internalIdCounter = 0; // Counter for internalId on requests.

  //Open requests, keyed by internalId, mutexed by the mutex
  std::mutex openRequestsMutex;
  std::map<int64_t, AnalyzeRequest*> openRequests;

  auto reportError = [&pushToWrite,&logger,&logErrorsAndWarnings](const string& s) {
    json ret;
    ret["error"] = s;
    pushToWrite(new string(ret.dump()));
    if(logErrorsAndWarnings)
      logger.write("Error: " + ret.dump());
  };
  auto reportErrorForId = [&pushToWrite,&logger,&logErrorsAndWarnings](const string& id, const string& field, const string& s) {
    json ret;
    ret["id"] = id;
    ret["field"] = field;
    ret["error"] = s;
    pushToWrite(new string(ret.dump()));
    if(logErrorsAndWarnings)
      logger.write("Error: " + ret.dump());
  };
  auto reportWarningForId = [&pushToWrite,&logger,&logErrorsAndWarnings](const string& id, const string& field, const string& s) {
    json ret;
    ret["id"] = id;
    ret["field"] = field;
    ret["warning"] = s;
    pushToWrite(new string(ret.dump()));
    if(logErrorsAndWarnings)
      logger.write("Warning: " + ret.dump());
  };

  //Report analysis for which we don't actually have results. This is used when something is user-terminated before being actually
  //analyzed properly. Only used outside of search too
  auto reportNoAnalysis = [&pushToWrite](const AnalyzeRequest* request) {
    json ret;
    ret["id"] = request->id;
    ret["turnNumber"] = request->turnNumber;
    ret["isDuringSearch"] = false;
    ret["noResults"] = true;
    pushToWrite(new string(ret.dump()));
  };

  //Returns false if no analysis was reportable due to there being no root node or search results.
  auto reportAnalysis = [&](const AnalyzeRequest* request, const Search* search, bool isDuringSearch) {
    json ret;
    ret["id"] = request->id;
    ret["turnNumber"] = request->turnNumber;
    ret["isDuringSearch"] = isDuringSearch;

    bool success = search->getAnalysisJson(
      request->perspective,
#ifdef KATAHEX
      request->analysisPVLen, request->includePolicy,
      request->includePVVisits,
#else
      request->analysisPVLen, preventEncore, request->includePolicy,
      request->includeOwnership,request->includeOwnershipStdev,
      request->includeMovesOwnership,request->includeMovesOwnershipStdev,
      request->includePVVisits,
      request->includeNoResultValue,
#endif
      ret
    );

    if(success)
      pushToWrite(new string(ret.dump()));
    return success;
  };

#ifndef KATAHEX
  // Common eval cache for all analysis threads
  std::shared_ptr<EvalCacheTable> evalCache = nullptr;
  if(defaultParams.useEvalCache) {
    evalCache = std::make_shared<EvalCacheTable>(defaultParams.subtreeValueBiasTableNumShards);
  }

#endif
  auto analysisLoop = [&](AsyncBot* bot, int threadIdx) {
    while(true) {
      std::pair<std::pair<int64_t,int64_t>,AnalyzeRequest*> analysisItem;
      bool suc = toAnalyzeQueue.waitPop(analysisItem);
      if(!suc)
        break;
      AnalyzeRequest* request = analysisItem.second;
      int expected = AnalyzeRequest::STATUS_IN_QUEUE;
      //If it's already terminated, then there's nothing for us to do
      if(!request->status.compare_exchange_strong(expected, AnalyzeRequest::STATUS_POPPED, std::memory_order_acq_rel)) {
        testAssert(expected == AnalyzeRequest::STATUS_TERMINATED);
      }
      //Else, the request is live and we marked it as popped
      else {
        bot->setPosition(request->nextPla,request->board,request->hist);
#ifndef KATAHEX
        bot->setAlwaysIncludeOwnerMap(request->includeOwnership || request->includeOwnershipStdev || request->includeMovesOwnership || request->includeMovesOwnershipStdev);
#endif
        bot->setParams(request->params);
        bot->setAvoidMoveUntilByLoc(request->avoidMoveUntilByLocBlack,request->avoidMoveUntilByLocWhite);

        Player pla = request->nextPla;
        double searchFactor = 1.0;

        //Handle termination between the time we pop and the search starts
        std::function<void()> onSearchBegun = [&request,&bot,&threadIdx,&openRequestsMutex]() {
          //Try to record that we're handling this request and indicate that the search is started by this thread
          int expected2 = AnalyzeRequest::STATUS_POPPED;
          //If it was terminated, then stop our search
          if(!request->status.compare_exchange_strong(expected2, threadIdx, std::memory_order_acq_rel)) {
            testAssert(expected2 == AnalyzeRequest::STATUS_TERMINATED);
            bot->stopWithoutWait();
#ifdef KATAHEX
            return;
#endif
          }
          //Apply the focus only now that our thread index is recorded, so that a set_focus action either updated
          //the fields we read here or saw our thread index and set the focus on the bot itself. See updateAnalysisRequests.
          {
            std::lock_guard<std::mutex> lock(openRequestsMutex);
            bot->setRootFocus(request->focusMoves,request->focusWeights,request->focusProb);
          }
        };

        if(request->reportDuringSearch) {
          std::function<void(const Search* search)> callback = [&request,&reportAnalysis](const Search* search) {
            const bool isDuringSearch = true;
            reportAnalysis(request,search,isDuringSearch);
          };
          bot->genMoveSynchronousAnalyze(
            pla, TimeControls(), searchFactor,
            request->reportDuringSearchEvery, request->firstReportDuringSearchAfter,
            callback, onSearchBegun
          );
        }
        else {
          bot->genMoveSynchronous(pla, TimeControls(), searchFactor, onSearchBegun);
        }

        if(logSearchInfo) {
          ostringstream sout;
#ifdef KATAHEX
          PlayUtils::printGenmoveLog(sout,bot->getSearch(),nnEval,Board::NULL_LOC,NAN,request->perspective);
#else
          PlayUtils::printGenmoveLog(sout,bot->getSearch(),nnEval,Board::NULL_LOC,NAN,request->perspective,false,logSearchTreeOptions);
#endif
          logger.write(sout.str());
        }

        {
          const bool isDuringSearch = false;
          const Search* search = bot->getSearch();
          bool analysisWritten = reportAnalysis(request,search,isDuringSearch);
          //If the search didn't have any root or root neural net output, it must have been interrupted and we must be quitting imminently
          if(!analysisWritten) {
            //If the reason we stopped was because we noticed a terminate, then we will write out a dummy response even if we didn't have
            //enough info to generate a real one, to fulfill a promise in the API docs that we always write something.
            if(request->status.load(std::memory_order_acquire) == AnalyzeRequest::STATUS_TERMINATED)
              reportNoAnalysis(request);
            //Otherwise, this case is only possible if we're just shutting down
            else
              logger.write("Note: Search quitting due to no visits - this is normal and possible when shutting down but a bug under any other situation.");
          }
        }
      }

      //Free up bot resources in case it's a while before we do more search
      bot->clearSearch();

      //This request is no longer open
      {
        std::lock_guard<std::mutex> lock(openRequestsMutex);
        openRequests.erase(request->internalId);
      }
      delete request;
    }
  };
  auto analysisLoopProtected = [&logger,&analysisLoop](AsyncBot* bot, int threadIdx) {
    Logger::logThreadUncaught("analysis loop", &logger, [&](){ analysisLoop(bot, threadIdx); });
  };

  vector<std::thread> threads;
  std::thread write_thread = std::thread(writeLoop);
  vector<AsyncBot*> bots;
  for(int threadIdx = 0; threadIdx<numAnalysisThreads; threadIdx++) {
    string searchRandSeed = Global::uint64ToHexString(seedRand.nextUInt64()) + Global::uint64ToHexString(seedRand.nextUInt64());
#ifdef KATAHEX
    AsyncBot* bot = new AsyncBot(defaultParams, nnEval, &logger, searchRandSeed);
#else
    AsyncBot* bot = new AsyncBot(defaultParams, nnEval, humanEval, &logger, searchRandSeed);
#endif
    bot->setCopyOfExternalPatternBonusTable(patternBonusTable);
#ifndef KATAHEX
    bot->setExternalEvalCache(evalCache);
#endif
    threads.emplace_back(analysisLoopProtected,bot,threadIdx);
    bots.push_back(bot);
  }

  logger.write("Analyzing up to " + Global::intToString(numAnalysisThreads) + " positions at a time in parallel");
  logger.write("Started, ready to begin handling requests");
  if(!logToStderr) {
    cerr << "Started, ready to begin handling requests" << endl;
  }

  auto requestLoop = [&]() {
    string line;
    json input;
    while(getline(cin,line)) {
      line = Global::trim(line);
      if(line.length() == 0)
        continue;

      if(logAllRequests)
        logger.write("Request: " + line);

      try {
        input = json::parse(line);
      }
      catch(nlohmann::detail::exception& e) {
        reportError(e.what() + string(" - could not parse input line as json request: ") + line);
        continue;
      }

      if(!input.is_object()) {
        reportError("Request line was valid json but was not an object, ignoring: " + input.dump());
        continue;
      }

      if(input.find("id") == input.end() || !input["id"].is_string()) {
        reportError("Request must have a string \"id\" field");
        continue;
      }

      AnalysisOptions rbase;
      rbase.id = input["id"].get<string>();
      AnalysisRequestParser parser(input,rbase.id,reportErrorForId);

      //Special actions
      if(input.find("action") != input.end() && input["action"].is_string()) {
        string action = input["action"].get<string>();
        auto broadActionKeysIter = broadActionKeys.find(action);
        if(warnUnusedFields && broadActionKeysIter != broadActionKeys.end()) {
          const std::set<string>& actionKeys = broadActionKeysIter->second;
          string typoField;
          string typoOf;
          for(auto it = input.begin(); it != input.end() && typoField.empty(); ++it) {
            if(it.key() == "id" || it.key() == "action" || actionKeys.find(it.key()) != actionKeys.end())
              continue;
            for(const string& actionKey: actionKeys) {
              if(caseInsensitiveEditDistance(it.key(), actionKey) <= 1) {
                typoField = it.key();
                typoOf = actionKey;
                break;
              }
            }
          }
          if(!typoField.empty()) {
            reportErrorForId(
              rbase.id, typoField,
              "Field looks like a typo of '" + typoOf + "', so the '" + action + "' action was not performed (set warnUnusedFields=false in the config to disable this check)"
            );
            continue;
          }
        }

        if(action == "query_version") {
          input["version"] = Version::getKataGoVersion();
          input["git_hash"] = Version::getGitRevision();
          pushToWrite(new string(input.dump()));
        }
#ifndef KATAHEX
        else if(action == "query_models") {
          input["models"] = json::array();
          if(nnEval != NULL) {
            json modelInfo;
            modelInfo["name"] = nnEval->getModelName();
            modelInfo["internalName"] = nnEval->getInternalModelName();
            modelInfo["maxBatchSize"] = nnEval->getMaxBatchSize();
            modelInfo["usesHumanSLProfile"] = nnEval->requiresSGFMetadata();
            modelInfo["version"] = nnEval->getModelVersion();
            modelInfo["usingFP16"] = nnEval->getUsingFP16Mode().toString();
            input["models"].push_back(modelInfo);
          }
          if(humanEval != NULL) {
            json modelInfo;
            modelInfo["name"] = humanEval->getModelName();
            modelInfo["internalName"] = humanEval->getInternalModelName();
            modelInfo["maxBatchSize"] = humanEval->getMaxBatchSize();
            modelInfo["usesHumanSLProfile"] = humanEval->requiresSGFMetadata();
            modelInfo["version"] = humanEval->getModelVersion();
            modelInfo["usingFP16"] = humanEval->getUsingFP16Mode().toString();
            input["models"].push_back(modelInfo);
          }
          pushToWrite(new string(input.dump()));
        }
#endif
        else if(action == "clear_cache") {
          //This should be thread-safe.
          nnEval->clearCache();
#ifndef KATAHEX
          if(humanEval != NULL)
            humanEval->clearCache();
          if(evalCache != nullptr)
            evalCache->clear();
#endif
          pushToWrite(new string(input.dump()));
        }
        else if(action == "terminate" || action == "terminate_all" || action == "set_focus") {
          if(updateAnalysisRequests(action,parser,openRequestsMutex,openRequests,bots,reportNoAnalysis))
            pushToWrite(new string(input.dump()));
        }
        else {
#ifdef KATAHEX
          reportErrorForId(rbase.id, "action", "'action' field must be 'query_version' or 'clear_cache' or 'terminate' or 'terminate_all' or 'set_focus'");
#else
          reportErrorForId(rbase.id, "action", "'action' field must be 'query_version' or 'query_models' or 'clear_cache' or 'terminate' or 'terminate_all' or 'set_focus'");
#endif
        }

        continue;
      }

      //Defaults
      rbase.params = defaultParams;
      rbase.perspective = defaultPerspective;
      rbase.analysisPVLen = analysisPVLen;

      int boardXSize, boardYSize;
#ifdef KATAHEX
      if(!parser.boardSize(boardXSize,boardYSize,nnEval->getNNXLen(),nnEval->getNNYLen(),nnEval->getRequireExactNNLen()))
        continue;
      if(!Board::isValidSizeForShape(boardXSize,boardYSize,boardShape)) {
        reportErrorForId(rbase.id, "boardXSize", "Board dimensions are not valid for boardShape " + BoardShapeIO::toString(boardShape));
        continue;
      }
      Board board(boardXSize,boardYSize,boardShape);
#else
      const bool requireExact = nnEval->getRequireExactNNLen() || (humanEval != NULL && humanEval->getRequireExactNNLen());
      if(!parser.boardSize(boardXSize,boardYSize,nnEval->getNNXLen(),nnEval->getNNYLen(),requireExact))
        continue;
      Board board(boardXSize,boardYSize);
#endif

      vector<Move> placements, moveHistory;
      Player initialPlayer = C_EMPTY;
      if(!parser.position(board,placements,moveHistory,initialPlayer))
        continue;

      vector<bool> shouldAnalyze(moveHistory.size()+1,false);
      std::map<int,int64_t> priorities;
      Rules rules;
      if(!parser.turns(shouldAnalyze,priorities) || !parser.rules(rules))
        continue;

#ifndef KATAHEX
      if(input.find("komi") != input.end()) {
        double komi;
        static_assert(Rules::MIN_USER_KOMI == -400.0f, "");
        static_assert(Rules::MAX_USER_KOMI == 400.0f, "");
        const char* msg = "Must be a integer or half-integer from -400.0 to 400.0";
        bool suc = parser.number("komi", komi, Rules::MIN_USER_KOMI, Rules::MAX_USER_KOMI, msg);
        if(!suc)
          continue;
        rules.komi = (float)komi;
        if(!Rules::komiIsIntOrHalfInt(rules.komi)) {
          reportErrorForId(rbase.id, "komi", msg);
          continue;
        }
      }

      if(input.find("whiteHandicapBonus") != input.end()) {
        if(!input["whiteHandicapBonus"].is_string()) {
          reportErrorForId(rbase.id, "whiteHandicapBonus", "Must be a string");
          continue;
        }
        string s = input["whiteHandicapBonus"].get<string>();
        try {
          int whiteHandicapBonusRule = Rules::parseWhiteHandicapBonusRule(s);
          rules.whiteHandicapBonusRule = whiteHandicapBonusRule;
        }
        catch(const StringError& err) {
          reportErrorForId(rbase.id, "whiteHandicapBonus", err.what());
          continue;
        }
      }

#endif
      if(input.find("overrideSettings") != input.end()) {
        json settings = input["overrideSettings"];
        if(!settings.is_object()) {
          reportErrorForId(rbase.id, "overrideSettings", "Must be an object");
          continue;
        }
        std::map<string,string> overrideSettings;
        for(auto it = settings.begin(); it != settings.end(); ++it) {
          overrideSettings[it.key()] = it.value().is_string() ? it.value().get<string>(): it.value().dump(); // always convert to string
        }

        // Reload settings to allow overrides
        if(!overrideSettings.empty()) {
          try {
            ConfigParser localCfg(cfg);
            //Ignore any unused keys in the ORIGINAL config, but not the overridden ones, so that overrides of keys
            //that are only read at startup are reported whether or not the config file also contains them.
            localCfg.markAllKeysUsedWithPrefix("");
            localCfg.overrideKeys(overrideSettings,Setup::getMutexKeySets());
            for(auto it = overrideSettings.begin(); it != overrideSettings.end(); ++it)
              localCfg.unsetUsedKey(it->first);
            localCfg.applyAlias("numSearchThreadsPerAnalysisThread", "numSearchThreads");
            loadParams(localCfg, rbase.params, rbase.perspective, defaultPerspective);
            SearchParams::failIfParamsDifferOnUnchangeableParameter(defaultParams,rbase.params);
            //Soft failure on override keys that the per-query settings do not use
            vector<string> unusedKeys = localCfg.unusedKeys();
            if(unusedKeys.size() > 0) {
              reportWarningForId(rbase.id, "overrideSettings", string("Unknown config params, or params that cannot be changed per query: ") + Global::concat(unusedKeys,","));
            }
#ifndef KATAHEX
            //Only check the query's own humanSLProfile. A profile from the config file was already checked at startup.
            bool settingHumanSLProfile = overrideSettings.find("humanSLProfile") != overrideSettings.end() && overrideSettings["humanSLProfile"].size() > 0;
            ostringstream out;
            if(settingHumanSLProfile && Setup::maybeWarnHumanSLParams(rbase.params,nnEval,humanEval,out,NULL)) {
              throw StringError(out.str());
            }
#endif
          }
          catch(const StringError& exception) {
            reportErrorForId(rbase.id, "overrideSettings", string("Could not set settings: ") + exception.what());
            continue;
          }
        }
      }

      if(!parser.searchParams(rbase.params,rbase.analysisPVLen) ||
#ifdef KATAHEX
         !parser.optionalBool("includePolicy",rbase.includePolicy) ||
         !parser.optionalBool("includePVVisits",rbase.includePVVisits))
#else
         !parser.optionalBool("includeMovesOwnership",rbase.includeMovesOwnership) ||
         !parser.optionalBool("includeMovesOwnershipStdev",rbase.includeMovesOwnershipStdev) ||
         !parser.optionalBool("includeOwnership",rbase.includeOwnership) ||
         !parser.optionalBool("includeOwnershipStdev",rbase.includeOwnershipStdev) ||
         !parser.optionalBool("includePolicy",rbase.includePolicy) ||
         !parser.optionalBool("includePVVisits",rbase.includePVVisits) ||
         !parser.optionalBool("includeNoResultValue",rbase.includeNoResultValue))
#endif
        continue;
      if(!parser.reports(rbase.reportDuringSearch,rbase.reportDuringSearchEvery,rbase.firstReportDuringSearchAfter) ||
         !parser.priority(rbase.priority))
        continue;

      if(!parser.moveRestrictions(board,rbase.avoidMoveUntilByLocBlack,rbase.avoidMoveUntilByLocWhite) ||
         !parser.focus(board,rbase.focusMoves,rbase.focusWeights,rbase.focusProb))
        continue;

      for(int i = 0; i<placements.size(); i++) {
        board.setStone(placements[i].loc,placements[i].pla);
      }

      if(initialPlayer == C_EMPTY) {
        if(moveHistory.size() > 0)
          initialPlayer = moveHistory[0].pla;
        else
#ifdef KATAHEX
          initialPlayer = P_BLACK;
#else
          initialPlayer = BoardHistory::numHandicapStonesOnBoard(board) > 0 ? P_WHITE : P_BLACK;
#endif
      }

#ifndef KATAHEX
      bool rulesWereSupported;
      Rules supportedRules = nnEval->getSupportedRules(rules,rulesWereSupported);
      if(!rulesWereSupported) {
        ostringstream out;
        out << "Rules " << rules << " not supported by neural net, using " << supportedRules << " instead";
        reportWarningForId(rbase.id, "rules", out.str());
        rules = supportedRules;
      }

#endif
      Player nextPla = initialPlayer;
#ifdef KATAHEX
      BoardHistory hist(board,nextPla,rules);
#else
      //Keep this request's history consistent with the BoardHistoryModes that the search
      //for this request will resolve to. (The search would re-stamp its own copy anyway, but this keeps
      //any adjudication done during request setup/replay consistent with them.)
      BoardHistory hist(board,nextPla,rules,0,Search::resolveHistoryModes(rbase.params, nnEval));
      hist.setAssumeMultipleStartingBlackMovesAreHandicap(assumeMultipleStartingBlackMovesAreHandicap);

      if(warnUnusedFields) {
        for (auto it = input.begin(); it != input.end(); ++it) {
          if(expectedKeys.find(it.key()) == expectedKeys.end())
            reportWarningForId(rbase.id, it.key(), "Unexpected or unused field, do you have a typo? (set warnUnusedFields=false in the config to disable this warning)");
        }
      }
#endif

      //Build and enqueue requests
      vector<AnalyzeRequest*> newRequests;
      bool foundIllegalMove =  false;
      for(int turnNumber = 0; turnNumber <= moveHistory.size(); turnNumber++) {
        if(shouldAnalyze[turnNumber]) {
          int64_t priority = rbase.priority;
          if(priorities.size() > 0) {
            testAssert(priorities.size() > newRequests.size());
            testAssert(priorities.find(turnNumber) != priorities.end());
            priority = priorities[turnNumber];
          }

          newRequests.push_back(new AnalyzeRequest(rbase,internalIdCounter++,turnNumber,priority,board,hist,nextPla));
        }
        if(turnNumber >= moveHistory.size())
          break;

        Player movePla = moveHistory[turnNumber].pla;
        Loc moveLoc = moveHistory[turnNumber].loc;
#ifdef KATAHEX
        if(movePla != nextPla) {
          hist.clear(board,movePla,rules);
        }

        bool suc = hist.makeBoardMoveTolerant(board,moveLoc,movePla);
#else
        if(movePla != nextPla)
          hist.restartWithPlayerToMove(board,movePla);

        bool suc = hist.makeBoardMoveTolerant(board,moveLoc,movePla,preventEncore);
#endif
        if(!suc) {
          reportErrorForId(rbase.id, "moves", "Illegal move " + Global::intToString(turnNumber) + ": " + Location::toString(moveLoc,board));
          foundIllegalMove = true;
          break;
        }
        nextPla = getOpp(movePla);
      }

      if(foundIllegalMove) {
        for(int i = 0; i<newRequests.size(); i++)
          delete newRequests[i];
        newRequests.clear();
        continue;
      }

      //Add all requests to open requests
      {
        std::lock_guard<std::mutex> lock(openRequestsMutex);
        for(int i = 0; i<newRequests.size(); i++) {
          openRequests[newRequests[i]->internalId] = newRequests[i];
        }
      }
      //Push into queue for processing
      for(int i = 0; i<newRequests.size(); i++) {
        //Compare first by user-provided priority, and next breaks ties by preferring earlier requests.
        std::pair<int64_t,int64_t> priorityKey = std::make_pair(newRequests[i]->priority, -numRequestsSoFar);
        bool suc = toAnalyzeQueue.forcePush( std::make_pair(priorityKey, newRequests[i]) );
        testAssert(suc);
        numRequestsSoFar++;
      }
      newRequests.clear();
    }
  };

  //If request loop raises an exception, we need to log here BEFORE destructing main context, because in some cases
  //gameThreads[i].join() will abort without useful exception due to thread not being joinable,
  //hiding the real exception.
  Logger::logThreadUncaught("request loop", &logger, requestLoop);

  if(quitWithoutWaiting) {
    //Making this readOnly will halt futher output that isn't already queued and signal the write loop thread to terminate.
    toWriteQueue.setReadOnly();
    //Making this readOnly should signal the analysis loop threads to terminate once they have nothing left.
    toAnalyzeQueue.setReadOnly();
    //Interrupt any searches going on to help the analysis threads realize to terminate faster.
    for(int i = 0; i<bots.size(); i++)
      bots[i]->stopWithoutWait();
    for(int i = 0; i<bots.size(); i++)
      bots[i]->setKilled();
    for(int i = 0; i<threads.size(); i++)
      threads[i].join();
    write_thread.join();
  }
  else {
    //Making this readOnly should signal the analysis loop threads to terminate once they have nothing left.
    toAnalyzeQueue.setReadOnly();
    //Wait patiently for everything to finish
    for(int i = 0; i<threads.size(); i++)
      threads[i].join();
    //Signal the write loop thread to terminate
    toWriteQueue.setReadOnly();
    write_thread.join();
  }

  for(int i = 0; i<bots.size(); i++)
    delete bots[i];

  logger.write(nnEval->getModelFileName());
  logger.write("NN rows: " + Global::int64ToString(nnEval->numRowsProcessed()));
  logger.write("NN batches: " + Global::int64ToString(nnEval->numBatchesProcessed()));
  logger.write("NN avg batch size: " + Global::doubleToString(nnEval->averageProcessedBatchSize()));
#ifndef KATAHEX
  if(humanEval != NULL) {
    logger.write(humanEval->getModelFileName());
    logger.write("NN rows: " + Global::int64ToString(humanEval->numRowsProcessed()));
    logger.write("NN batches: " + Global::int64ToString(humanEval->numBatchesProcessed()));
    logger.write("NN avg batch size: " + Global::doubleToString(humanEval->averageProcessedBatchSize()));
  }
#endif
  delete nnEval;
#ifndef KATAHEX
  delete humanEval;
  NeuralNet::globalCleanup();
  ScoreValue::freeTables();
#endif
  logger.write("All cleaned up, quitting");
  return 0;
}
