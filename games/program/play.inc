struct SearchLimitsThisMove {
  SearchParams params;
  bool clearSearch;
  float targetWeight = 1.0f;
  Loc hintLoc = Board::NULL_LOC;
};

static SearchLimitsThisMove getSearchLimitsThisMove(
  const Search& bot, Player pla, const PlaySettings& settings, Rand& gameRand,
  const vector<double>& winLossValues, const vector<double>& drawValues,
  bool clearBotBeforeSearch, const OtherGameProperties& props
) {
  SearchLimitsThisMove limits{bot.searchParams,clearBotBeforeSearch};
  SearchParams& params = limits.params;
  // Selfplay uses LCB for the policy target but not for playing the move.
  if(settings.forSelfPlay)
    params.useLcbForSelection = false;

  double cheapSearchProb = settings.cheapSearchProb;
  if(props.hintLoc != Board::NULL_LOC) {
    const size_t turn = bot.getRootHist().moveHistory.size();
    if(props.hintTurn == turn && props.hintPosHash == bot.getRootBoard().pos_hash) {
      limits.hintLoc = props.hintLoc;
      const double cap = (double)(1LL << 50);
      params.maxVisits = (int64_t)ceil(std::min(cap,params.maxVisits * 4.0));
      params.maxPlayouts = (int64_t)ceil(std::min(cap,params.maxPlayouts * 4.0));
    }
    if(props.hintTurn + 6 > turn)
      cheapSearchProb *= 0.5;
  }

  if(limits.hintLoc == Board::NULL_LOC && cheapSearchProb > 0.0 && gameRand.nextBool(cheapSearchProb)) {
    if(settings.cheapSearchVisits <= 0)
      throw StringError("playSettings.cheapSearchVisits <= 0");
    if(settings.cheapSearchVisits > params.maxVisits)
      throw StringError("playSettings.cheapSearchVisits > maxVisits");

    params.maxVisits = settings.cheapSearchVisits;
    params.maxPlayouts = std::min(params.maxPlayouts,params.maxVisits);
    limits.targetWeight = settings.cheapSearchTargetWeight;
    if(limits.targetWeight <= 0.0f) {
      // Reuse the tree without adding root noise for an unrecorded move.
      limits.clearSearch = false;
      params.rootNoiseEnabled = false;
      params.rootPolicyTemperature = 1.0;
      params.rootPolicyTemperatureEarly = 1.0;
      params.rootFpuLossProp = params.fpuLossProp;
      params.rootFpuReductionMax = params.fpuReductionMax;
      params.rootDesiredPerChildVisitsCoeff = 0.0;
      params.rootNumSymmetriesToSample = 1;
    }
  }
  else if(limits.hintLoc == Board::NULL_LOC && settings.reduceVisits) {
    if(settings.reducedVisitsMin <= 0)
      throw StringError("playSettings.reducedVisitsMin <= 0");
    if(settings.reducedVisitsMin > params.maxVisits)
      throw StringError("playSettings.reducedVisitsMin > maxVisits");

    assert(winLossValues.size() == drawValues.size());
    const size_t lookback = settings.reduceVisitsThresholdLookback;
    if(winLossValues.size() >= lookback) {
      // Reduce visits when all recent searches agree on a win, loss, or draw.
      double minWin = 1.0, minLoss = 1.0, minDraw = 1.0;
      for(size_t i = winLossValues.size() - lookback; i < winLossValues.size(); i++) {
        minWin = std::min(minWin,winLossValues[i]);
        minLoss = std::min(minLoss,-winLossValues[i]);
        minDraw = std::min(minDraw,drawValues[i]);
      }
      const double confidence = std::max({minWin,minLoss,minDraw});
      if(confidence > settings.reduceVisitsThreshold) {
        const double progress = (confidence - settings.reduceVisitsThreshold) / (1.0 - settings.reduceVisitsThreshold);
        const double reduction = progress * progress;
        auto reduce = [&](int64_t budget) {
          const int64_t minimum = std::min(budget,(int64_t)settings.reducedVisitsMin);
          return std::max(minimum,(int64_t)round(budget + reduction * (minimum - budget)));
        };
        params.maxVisits = reduce(params.maxVisits);
        params.maxPlayouts = reduce(params.maxPlayouts);
        limits.targetWeight = (float)(1.0f + reduction * (settings.reducedVisitsWeight - 1.0f));
      }
    }
  }

  if(props.playoutDoublingAdvantage != 0.0 && props.playoutDoublingAdvantagePla != C_EMPTY) {
    // Split the combined budget between the two players, clearing any reused tree.
    limits.clearSearch = true;
    params.playoutDoublingAdvantage = props.playoutDoublingAdvantage;
    params.playoutDoublingAdvantagePla = props.playoutDoublingAdvantagePla;
    const double ratio = pow(2.0,props.playoutDoublingAdvantage);
    const double factor = 2.0 * ((pla == props.playoutDoublingAdvantagePla ? ratio : 1.0) / (ratio + 1.0));
    params.maxVisits = std::max<int64_t>(5,(int64_t)round(params.maxVisits * factor));
    params.maxPlayouts = std::max<int64_t>(5,(int64_t)round(params.maxPlayouts * factor));
  }
  return limits;
}

static Loc runBotWithLimits(Search& bot, Player pla, const SearchLimitsThisMove& limits) {
  if(limits.clearSearch)
    bot.clearSearch();

  const SearchParams original = bot.searchParams;
  bot.searchParams = limits.params;
  if(limits.hintLoc != Board::NULL_LOC)
    bot.setRootHintLoc(limits.hintLoc);
  Loc loc = bot.runWholeSearchAndGetMove(pla);
  if(limits.hintLoc != Board::NULL_LOC)
    bot.setRootHintLoc(Board::NULL_LOC);
  bot.searchParams = original;
  return loc;
}

static void adjustTargetWeights(
  FinishedGameData& data, const vector<ReportedSearchValues>& rawNNValues, const PlaySettings& settings, int boardArea
) {
  auto& targets = data.targetsByTurn;
  const auto& values = data.whiteValueTargetsByTurn;
  assert(values.size() == targets.size() + 1);
  assert(rawNNValues.size() == targets.size());
  if(settings.policySurpriseDataWeight <= 0 && settings.valueSurpriseDataWeight <= 0)
    return;

  // Compare each raw prediction to a moving average of future search results.
  const double nowFactor = 1.0 / (1.0 + boardArea * 0.016);
  double win = values.back().win;
  double loss = values.back().loss;
  double noResult = values.back().noResult;
  vector<double> valueSurprise(targets.size());
  for(int i = (int)targets.size()-1; i >= 0; i--) {
    win += nowFactor * (values[i].win - win);
    loss += nowFactor * (values[i].loss - loss);
    noResult += nowFactor * (values[i].noResult - noResult);

    const auto& raw = rawNNValues[i];
    double surprise = 0.0;
    if(win > 1e-100) surprise += win * (log(win) - log(std::max((double)raw.winValue,1e-100)));
    if(loss > 1e-100) surprise += loss * (log(loss) - log(std::max((double)raw.lossValue,1e-100)));
    if(noResult > 1e-100) surprise += noResult * (log(noResult) - log(std::max((double)raw.noResultValue,1e-100)));
    valueSurprise[i] = std::clamp(surprise,0.0,1.0);
  }

  double sumWeights = 0.0, sumPolicy = 0.0, sumValue = 0.0;
  for(size_t i = 0; i < targets.size(); i++) {
    const SearchTargets& t = targets[i];
    assert(t.targetWeight >= 0.0 && t.targetWeight <= 1.0 && t.policySurprise >= 0.0);
    sumWeights += t.targetWeight;
    sumPolicy += t.policySurprise * t.targetWeight;
    sumValue += valueSurprise[i] * t.targetWeight;
  }
  if(sumWeights < 1.0)
    return;

  // Limit the effect of value surprise in games with nearly constant evaluations.
  const double policyWeight = settings.policySurpriseDataWeight;
  double valueWeight = settings.valueSurpriseDataWeight;
  const double averageValue = sumValue / sumWeights;
  if(averageValue < 0.010)
    valueWeight *= averageValue / 0.010;

  // A shallow search can still contribute if its policy is unusually surprising.
  const double threshold = (sumPolicy / sumWeights) * 1.5;
  auto policyContribution = [threshold](const SearchTargets& t) {
    return t.targetWeight * t.policySurprise + (1 - t.targetWeight) * std::max(0.0,t.policySurprise - threshold);
  };
  double totalPolicy = 0.0;
  for(const SearchTargets& t : targets)
    totalPolicy += policyContribution(t);
  totalPolicy = std::max(totalPolicy,1e-10);
  sumValue = std::max(sumValue,1e-10);

  for(size_t i = 0; i < targets.size(); i++) {
    SearchTargets& t = targets[i];
    const double valueContribution = t.targetWeight * valueSurprise[i];
    t.targetWeight = (float)(
      (1.0 - policyWeight - valueWeight) * t.targetWeight
      + policyWeight * policyContribution(t) * sumWeights / totalPolicy
      + valueWeight * valueContribution * sumWeights / sumValue
    );
  }
}

std::unique_ptr<FinishedGameData> Play::runGame(
  const Board& startBoard, Player pla, const BoardHistory& startHist,
  MatchPairer::BotSpec& botSpecB, MatchPairer::BotSpec& botSpecW,
  const string& searchRandSeed, bool clearBotBeforeSearch,
  Logger& logger, bool logSearchInfo, bool logMoves,
  int maxMovesPerGame, const std::function<bool()>& shouldStop,
  const WaitableFlag* shouldPause,
  const PlaySettings& playSettings, const OtherGameProperties& otherGameProps,
  Rand& gameRand, const std::function<NNEvaluator*()>& checkForNewNNEval,
  const AfterInitialization& afterInitialization, const OnEachMove& onEachMove
) {
  const bool sameBot = botSpecB.botIdx == botSpecW.botIdx;
  auto black = std::make_unique<Search>(botSpecB.baseParams,botSpecB.nnEval,&logger,sameBot ? searchRandSeed : searchRandSeed + "@B");
  std::unique_ptr<Search> white;
  if(!sameBot)
    white = std::make_unique<Search>(botSpecW.baseParams,botSpecW.nnEval,&logger,searchRandSeed + "@W");

  Search* botB = black.get();
  Search* botW = sameBot ? botB : white.get();
  if(afterInitialization) {
    afterInitialization(botSpecB,botB);
    if(!sameBot)
      afterInitialization(botSpecW,botW);
  }

  auto gameData = std::make_unique<FinishedGameData>();
  Board board(startBoard);
  BoardHistory hist(startHist);
  assert(!(playSettings.forSelfPlay && !clearBotBeforeSearch));

  gameData->bName = botSpecB.botName;
  gameData->wName = botSpecW.botName;

  gameData->gameHash.hash0 = gameRand.nextUInt64();
  gameData->gameHash.hash1 = gameRand.nextUInt64();

  gameData->playoutDoublingAdvantagePla = otherGameProps.playoutDoublingAdvantagePla;
  gameData->playoutDoublingAdvantage = otherGameProps.playoutDoublingAdvantage;
  gameData->policyLocalFocusDist = botSpecB.baseParams.policyLocalFocusDist;
  gameData->policyLocalFocusPow = botSpecB.baseParams.policyLocalFocusPow;

  gameData->mode = FinishedGameData::MODE_NORMAL;

  //Might get overwritten next as we also play sgfposes and such with asym mode!
  //So this is just a best efforts to make it more prominent for most of the asymmetric games.
  if(gameData->playoutDoublingAdvantage != 0)
    gameData->mode = FinishedGameData::MODE_ASYM;

  if(otherGameProps.isSgfPos)
    gameData->mode = FinishedGameData::MODE_SGFPOS;
  if(otherGameProps.hintLoc != Board::NULL_LOC)
    gameData->mode = FinishedGameData::MODE_HINTPOS;

  //In selfplay, record all the policy maps and evals and such as well for training data
  bool recordFullData = playSettings.forSelfPlay;

  auto maybeCheckForNewNNEval = [&](int nextTurnIdx) {
    maybeSwitchModel(botB,botW,botSpecB,botSpecW,checkForNewNNEval,gameRand,*gameData,nextTurnIdx);
  };

  bool thisGameAllowResignation = playSettings.allowResignation &&
                                  ((!(playSettings.forSelfPlay)) || gameRand.nextBool(playSettings.selfplayResignProb));

  if(!otherGameProps.hasCompleteOpening) {
    if(gameRand.nextBool(playSettings.specialOpeningProb))
      RandomOpening::initializeSpecialOpening(*botW->nnEvaluator,board,hist,pla,gameRand);
    else if(gameRand.nextBool(playSettings.completelyRandomOpeningProb))
      RandomOpening::initializeCompletelyRandomOpening(
        board, hist, pla, gameRand, playSettings.completelyRandomOpeningFillRateAvg);
    else if(gameRand.nextBool(playSettings.forSelfPlay ? 0.99 : 1.0)) {
      if(board.numStonesOnBoard() != 0)
        cout << "board not empty when initialize opening" << endl;
      else
        RandomOpening::initializeBalancedRandomOpening(
          *botW->nnEvaluator,board,hist,pla,gameRand,playSettings.forSelfPlay);
    }
  }

  if(playSettings.initGamesWithPolicy && otherGameProps.hintLoc == Board::NULL_LOC && !otherGameProps.hasCompleteOpening) {
    double avgPolicyInitMoveNum =
      otherGameProps.isSgfPos ? playSettings.startPosesPolicyInitAvgMoveNum : playSettings.policyInitAvgMoveNum;
    if(avgPolicyInitMoveNum > 0) {
      double temperature = playSettings.policyInitAreaTemperature;
      assert(temperature > 0.0 && temperature < 10.0);
      PlayUtils::initializeGameUsingPolicy(botB, botW, board, hist, pla, gameRand, avgPolicyInitMoveNum, temperature);
    }
  }

  //Set in the starting board and history to gameData and both bots
  gameData->startBoard = board;
  gameData->startHist = hist;
  gameData->startPla = pla;

  botB->setPosition(pla,board,hist);
  if(botB != botW)
    botW->setPosition(pla,board,hist);

  vector<Loc> locsBuf;
  vector<double> playSelectionValuesBuf;

  vector<std::unique_ptr<SidePosition>> sidePositionsToSearch;

  vector<double> historicalMctsWinLossValues;
  vector<double> historicalMctsDrawValues;
  vector<ReportedSearchValues> rawNNValues;

  ClockTimer timer;

  bool drawEarlyEndGame =
    playSettings.allowEarlyDraw && (!playSettings.forSelfPlay || gameRand.nextBool(playSettings.earlyDrawProbSelfplay));

  //Main play loop
  for(int i = 0; i<maxMovesPerGame; i++) {
    if(hist.isGameFinished)
      break;
    if(stopRequested(shouldPause,shouldStop))
      break;

    Search* toMoveBot = pla == P_BLACK ? botB : botW;

    if(playSettings.matchVisitsTemp >= 0.0) {
      double temperature = playSettings.matchVisitsTemp / pow(1 + i / 2, playSettings.matchVisitsTempDecay);
      toMoveBot->searchParams.chosenMoveTemperatureEarly = temperature;
      toMoveBot->searchParams.chosenMoveTemperature = temperature;
    }

    const SearchLimitsThisMove limits = getSearchLimitsThisMove(
      *toMoveBot,pla,playSettings,gameRand,historicalMctsWinLossValues,historicalMctsDrawValues,clearBotBeforeSearch,otherGameProps
    );
    Loc loc = searchMove(*gameData,pla,timer,playSettings.recordTimePerMove,[&]() {
      return runBotWithLimits(*toMoveBot,pla,limits);
    });

    if(loc == Board::NULL_LOC || !toMoveBot->isLegalStrict(loc,pla))
      failIllegalMove(toMoveBot,logger,board,loc);
    if(logSearchInfo)
      logSearch(toMoveBot,logger,loc,otherGameProps,PrintTreeOptions().maxDepth(1).maxChildrenToShow(10));
    if(logMoves)
      logger.write("Move " + Global::uint64ToString(hist.moveHistory.size()) + " made: " + Location::toString(loc,board));

    ValueTargets whiteValueTargets;
    extractValueTargets(whiteValueTargets, toMoveBot, toMoveBot->rootNode);
    gameData->whiteValueTargetsByTurn.push_back(whiteValueTargets);

    SearchTargets& targets = gameData->targetsByTurn.emplace_back();
    if(!recordFullData)
      targets.unreducedNumVisits = toMoveBot->getRootVisits();
    else {
      extractSearchTargets(targets,toMoveBot,locsBuf,playSelectionValuesBuf);
      targets.nnRawStats = computeNNRawStats(toMoveBot,board,hist,pla);
      targets.targetWeight = limits.targetWeight;
      rawNNValues.push_back(toMoveBot->getRootRawNNValuesRequireSuccess());

      queueSidePosition(*gameData,sidePositionsToSearch,board,hist,pla,loc,toMoveBot,playSettings,gameRand);
    }

    if(playSettings.allowResignation || playSettings.reduceVisits || playSettings.allowEarlyDraw) {
      ReportedSearchValues values = toMoveBot->getRootValuesRequireSuccess();
      historicalMctsWinLossValues.push_back(values.winLossValue);
      historicalMctsDrawValues.push_back(values.noResultValue);
    }

    if(onEachMove != nullptr)
      onEachMove(board, hist, pla, loc, historicalMctsWinLossValues, historicalMctsDrawValues, toMoveBot);

    playMove(botB,botW,board,hist,loc,pla);

    //Check for resignation
    if(thisGameAllowResignation && historicalMctsWinLossValues.size() >= playSettings.resignConsecTurns) {
      //Play at least some moves no matter what
      int minTurnForResignation = 1 + board.playableArea() / 10;
      if(i >= minTurnForResignation) {
        if(playSettings.resignThreshold > 0 || std::isnan(playSettings.resignThreshold))
          throw StringError("playSettings.resignThreshold > 0 || std::isnan(playSettings.resignThreshold)");

        if(PlayUtils::shouldResign(pla,historicalMctsWinLossValues,playSettings.resignThreshold,playSettings.resignConsecTurns))
          hist.setWinnerByResignation(getOpp(pla));
      }
    }

    // Check for drawEarlyEndGame
    if(drawEarlyEndGame && historicalMctsDrawValues.size() >= playSettings.earlyDrawConsecTurns) {
      bool shouldEndGameDraw = true;
      for(int i = 0; i < playSettings.earlyDrawConsecTurns; i++) {
        if(historicalMctsDrawValues[historicalMctsDrawValues.size() - i - 1] < playSettings.earlyDrawThreshold)
          shouldEndGameDraw = false;
      }
      if(shouldEndGameDraw)
        hist.setWinner(C_EMPTY);
    }

    testAssert(hist.moveHistory.size() < 0x1FFFffff);
    int nextTurnIdx = (int)hist.moveHistory.size();
    maybeCheckForNewNNEval(nextTurnIdx);

    pla = getOpp(pla);
  }

  gameData->endHist = hist;
  gameData->hitTurnLimit = !hist.isGameFinished;

  if(recordFullData) {
    gameData->hasFullData = true;
    auto& values = gameData->whiteValueTargetsByTurn;
    ValueTargets finalValue;
    if(hist.isGameFinished) {
      if(hist.winner == C_WHITE)
        finalValue.win = 1.0f;
      else if(hist.winner == C_BLACK)
        finalValue.loss = 1.0f;
      else
        finalValue.noResult = 1.0f;
    }
    values.push_back(finalValue);

    // Forced playouts bias the first evaluation of a hint position.
    if(otherGameProps.hintLoc != Board::NULL_LOC && values.size() > 1)
      values[0] = values[1];
    adjustTargetWeights(*gameData,rawNNValues,playSettings,board.playableArea());

    searchSidePositions(
      *gameData,sidePositionsToSearch,botB,botW,playSettings,logger,gameRand,locsBuf,playSelectionValuesBuf,
      shouldPause,shouldStop,maybeCheckForNewNNEval
    );

    // Keep the unrounded main-line weights for SGF. Resolve in main-line then side-position order.
    for(SearchTargets& targets : gameData->targetsByTurn) {
      float weight = (float)(playSettings.scaleDataWeight * targets.targetWeight);
      gameData->targetWeightByTurnUnrounded.push_back(weight);
      targets.targetWeight = resolveWeight(gameRand,weight);
    }
    for(const auto& sp : gameData->sidePositions)
      sp->targets.targetWeight = resolveWeight(gameRand,(float)(playSettings.scaleDataWeight * sp->targets.targetWeight));
  }

  return gameData;
}

GameRunner::GameRunner(ConfigParser& cfg, PlaySettings settings, Logger& logger)
  :GameRunner(cfg,std::nullopt,settings,logger)
{}

GameRunner::GameRunner(ConfigParser& cfg, const std::optional<string>& gameInitRandSeed, PlaySettings settings, Logger& logger)
  :logSearchInfo(cfg.getBool("logSearchInfo")),
   logMoves(cfg.getBool("logMoves")),
   maxMovesPerGame(cfg.getInt("maxMovesPerGame",0,1 << 30)),
   clearBotBeforeSearch(cfg.contains("clearBotBeforeSearch") && cfg.getBool("clearBotBeforeSearch")),
   playSettings(settings),
   gameInit(cfg,logger,gameInitRandSeed)
{}

const GameInitializer* GameRunner::getGameInitializer() const {
  return &gameInit;
}

FinishedGameData* GameRunner::runGame(
  const string& seed,
  const MatchPairer::BotSpec& bSpecB,
  const MatchPairer::BotSpec& bSpecW,
  const Sgf::PositionSample* startPosSample,
  Logger& logger,
  const std::function<bool()>& shouldStop,
  const WaitableFlag* shouldPause,
  const std::function<NNEvaluator*()>& checkForNewNNEval,
  const Play::AfterInitialization& afterInitialization,
  const Play::OnEachMove& onEachMove
) {
  MatchPairer::BotSpec botSpecB = bSpecB;
  MatchPairer::BotSpec botSpecW = bSpecW;
  PlaySettings settings = playSettings;
  Rand gameRand(seed + ":forGameRand");

  Board board;
  Player pla;
  BoardHistory hist;
  OtherGameProperties props;
  gameInit.createGame(board,pla,hist,botSpecB.baseParams,settings,props,startPosSample);
  const bool sameBot = botSpecB.botIdx == botSpecW.botIdx;
  if(settings.forSelfPlay) {
    assert(sameBot);
    if(settings.selfplayVisitScale > 0.0) {
      int cheapVisits = static_cast<int>(std::ceil(settings.selfplayVisitScale * std::pow(board.x_size,1.25)));
      settings.cheapSearchVisits = cheapVisits;
      settings.reducedVisitsMin = cheapVisits;
      botSpecB.baseParams.maxVisits = 8LL * cheapVisits;
    }
    botSpecW.baseParams = botSpecB.baseParams;
  }

  // A shared bot needs fresh root noise on each turn.
  auto gameData = Play::runGame(
    board,pla,hist,botSpecB,botSpecW,seed,clearBotBeforeSearch || sameBot,
    logger,logSearchInfo,logMoves,maxMovesPerGame,shouldStop,shouldPause,
    settings,props,gameRand,checkForNewNNEval,afterInitialization,onEachMove
  );
  if(shouldStop && shouldStop())
    return nullptr;
  return gameData.release();
}
