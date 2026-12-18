struct GTPEngine {
  GTPEngine(const GTPEngine&) = delete;
  GTPEngine& operator=(const GTPEngine&) = delete;

  const string nnModelFile;
  const int analysisPVLen;

  double staticPlayoutDoublingAdvantage;

  const double genmoveWideRootNoise;
  double analysisWideRootNoise;

  NNEvaluator* nnEval;
  AsyncBot* bot;
  BoardShape boardShape;

  //Stores the params we want to be using during genmoves or analysis
  SearchParams params;

  TimeControls bTimeControls;
  TimeControls wTimeControls;
  bool usingFallbackTimeControls = false;

  // Search can restart its history after a change of player. Keep the complete
  // game for undo, changes of rules and SGF output.
  Board initialBoard;
  Player initialPla;
  vector<Move> moveHistory;

  vector<double> recentWinLossValues;
  double lastSearchFactor;
  std::unique_ptr<PatternBonusTable> patternBonusTable;

  Player perspective;

  double genmoveTimeSum;

  GTPEngine(
    const string& modelFile, const SearchParams& initialParams, BoardShape initialBoardShape,
    double analysisWRN,
    Player persp, int pvLen,
    std::unique_ptr<PatternBonusTable>&& pbTable
  )
    :nnModelFile(modelFile),
     analysisPVLen(pvLen),
     staticPlayoutDoublingAdvantage(initialParams.playoutDoublingAdvantage),
     genmoveWideRootNoise(initialParams.wideRootNoise),
     analysisWideRootNoise(analysisWRN),
     nnEval(NULL),
     bot(NULL),
     boardShape(initialBoardShape),
     params(initialParams),
     bTimeControls(),
     wTimeControls(),
     initialBoard(),
     initialPla(P_BLACK),
     moveHistory(),
     recentWinLossValues(),
     lastSearchFactor(1.0),
     patternBonusTable(std::move(pbTable)),
     perspective(persp),
     genmoveTimeSum(0.0)
  {
  }

  ~GTPEngine() {
    stopAndWait();
    delete bot;
    delete nnEval;
  }

  void stopAndWait() {
    bot->stopAndWait();
  }

  Player sideToMove() const { return bot->getRootPla(); }
  const SearchParams& getGenmoveParams() const { return params; }

  //Specify -1 for the sizes for a default
  bool setOrResetBoardSize(ConfigParser& cfg, Logger& logger, Rand& seedRand, int boardXSize, int boardYSize, BoardShape newShape) {
    const bool wasDefault = boardXSize == -1 || boardYSize == -1;
    const bool forceMax = cfg.contains("gtpDebugForceMaxNNSize") && cfg.getBool("gtpDebugForceMaxNNSize");
    const int defaultX = wasDefault ? Board::DEFAULT_LEN : boardXSize;
    const int defaultY = wasDefault ? Board::DEFAULT_LEN : boardYSize;
    const auto buffer = Setup::loadNNBufferConfig(
      cfg,forceMax ? Board::MAX_LEN : defaultX,forceMax ? Board::MAX_LEN : defaultY,!forceMax
    );
    if(wasDefault) {
      boardXSize = buffer.xLen;
      boardYSize = buffer.yLen;
    }

    // Keep the current game when the requested board cannot be evaluated.
    if(boardXSize > buffer.xLen || boardYSize > buffer.yLen ||
       (buffer.requireExact && (boardXSize != buffer.xLen || boardYSize != buffer.yLen)))
      return false;
    if(!Board::isValidSizeForShape(boardXSize,boardYSize,newShape))
      return false;

    boardShape = newShape;
    if(nnEval != NULL && boardXSize == bot->getRootBoard().x_size && boardYSize == bot->getRootBoard().y_size) {
      bot->stopAndWait();
      clearBoard();
      return true;
    }
    if(nnEval != NULL) {
      assert(bot != NULL);
      bot->stopAndWait();
      delete bot;
      delete nnEval;
      bot = NULL;
      nnEval = NULL;
      logger.write("Cleaned up old neural net and bot");
    }

    nnEval = Setup::initializeNNEvaluator(
      nnModelFile,nnModelFile,cfg,logger,seedRand,params.numThreads,buffer,Setup::SETUP_FOR_GTP
    );
    logger.write("Loaded neural net with nnXLen " + Global::intToString(nnEval->getNNXLen()) + " nnYLen " + Global::intToString(nnEval->getNNYLen()));

    logger.write("Initializing board with boardXSize " + Global::intToString(boardXSize) + " boardYSize " + Global::intToString(boardYSize) + " boardShape " + BoardShapeIO::toString(boardShape));
    if(!logger.isLoggingToStderr())
      cerr << ("Initializing board with boardXSize " + Global::intToString(boardXSize) + " boardYSize " + Global::intToString(boardYSize) + " boardShape " + BoardShapeIO::toString(boardShape)) << endl;

    string searchRandSeed;
    if(cfg.contains("searchRandSeed"))
      searchRandSeed = cfg.getString("searchRandSeed");
    else
      searchRandSeed = Global::uint64ToString(seedRand.nextUInt64());

    bot = new AsyncBot(params, nnEval, &logger, searchRandSeed);
    bot->setCopyOfExternalPatternBonusTable(patternBonusTable);

    Board board(boardXSize,boardYSize,boardShape);
    setPosition(board,initialHistory(board,P_BLACK));
    return true;
  }

  static BoardHistory initialHistory(const Board& board, Player pla) {
    BoardHistory hist(board,pla,Rules());
    hist.setInitialTurnNumber(board.numStonesOnBoard());
    hist.setPassIsLoss(board.shape != BoardShape::Hex);
    return hist;
  }

  void setPosition(const Board& board, BoardHistory hist) {
    boardShape = board.shape;
    bot->setPosition(hist.presumedNextMovePla,board,hist);
    initialBoard = hist.initialBoard;
    initialPla = hist.initialPla;
    moveHistory = std::move(hist.moveHistory);
    recentWinLossValues.clear();
  }

  void clearBoard() {
    setPosition({});
  }

  bool setPosition(const vector<Move>& initialStones) {
    const Board& root = bot->getRootBoard();
    Board board(root.x_size,root.y_size,boardShape);
    if(!initialStones.empty() && !board.setStones(initialStones))
      return false;
    setPosition(board,initialHistory(board,P_BLACK));
    return true;
  }

  void setNoResultUtilityForWhite(double x) {
    params.noResultUtilityForWhite = x;
    bot->setParams(params);
  }
  void setTimeControls(const TimeControls& tc) {
    bTimeControls = tc;
    wTimeControls = tc;
    usingFallbackTimeControls = false;
  }
  string getParam(const string& name) const {
    if(name == "playoutDoublingAdvantage") return Global::doubleToString(staticPlayoutDoublingAdvantage);
    if(name == "analysisWideRootNoise") return Global::doubleToString(analysisWideRootNoise);
    if(name == "rootPolicyTemperature") return Global::doubleToString(params.rootPolicyTemperature);
    if(name == "numSearchThreads") return Global::intToString(params.numThreads);
    if(name == "maxVisits") return Global::int64ToString(params.maxVisits);
    if(name == "maxPlayouts") return Global::int64ToString(params.maxPlayouts);
    if(name == "maxTime") return Global::doubleToString(params.maxTime);
    throw StringError("Invalid parameter");
  }

  void setParam(const string& name, const string& value) {
    ConfigParser cfg(std::map<string,string>{{name,value}});
    if(name == "playoutDoublingAdvantage") {
      staticPlayoutDoublingAdvantage = cfg.getDouble(name,-3.0,3.0);
      return;
    }
    if(name == "analysisWideRootNoise") {
      analysisWideRootNoise = cfg.getDouble(name,0.0,5.0);
      return;
    }

    if(name == "rootPolicyTemperature")
      params.rootPolicyTemperature = cfg.getDouble(name,0.01,100.0);
    else if(name == "policyLocalFocusPow")
      params.policyLocalFocusPow = cfg.getDouble(name,0.0,5.0);
    else if(name == "policyLocalFocusDist")
      params.policyLocalFocusDist = cfg.getDouble(name,0.5,50.0);
    else if(name == "numSearchThreads")
      params.numThreads = cfg.getInt(name,1,1024);
    else if(name == "maxTime" || name == "maxVisits" || name == "maxPlayouts") {
      Setup::loadSearchLimits(cfg,"",params);
      // An explicit limit supersedes the default clock. Preserve any controller clock.
      if(usingFallbackTimeControls)
        setTimeControls(TimeControls());
    }
    else
      throw StringError("Unknown or invalid parameter: " + name);
    bot->setParams(params);
  }

  bool play(Loc loc, Player pla) {
    bool suc = bot->makeMove(loc,pla);
    if(suc)
      moveHistory.push_back(Move(loc,pla));
    return suc;
  }

  void writeSgf(ostream& out) const {
    BoardHistory hist = initialHistory(initialBoard,initialPla);
    Board board = initialBoard;
    for(const Move& move : moveHistory)
      hist.makeBoardMoveAssumeLegal(board,move.loc,move.pla);
    WriteSgf::writeSgf(out,"","",hist,NULL,true,false);
  }

  void replayMoves() {
    vector<Move> moves = std::move(moveHistory);
    setPosition(initialBoard,initialHistory(initialBoard,initialPla));
    for(const Move& move : moves) {
      bool suc = play(move.loc,move.pla);
      assert(suc);
      (void)suc;
    }
  }

  bool undo() {
    if(moveHistory.empty())
      return false;
    moveHistory.pop_back();
    replayMoves();
    return true;
  }

  void ponder() {
    bot->ponder(lastSearchFactor);
  }

  std::function<void(const Search*)> getAnalyzeCallback(Player pla, const AnalyzeArgs& args) {
    return [args,pla,this](const Search* search) {
      vector<AnalysisData> buf;
      const bool duplicateForSymmetries = true;
      search->getAnalysisData(buf,args.minMoves,false,analysisPVLen,duplicateForSymmetries);
      const Board& board = search->getRootBoard();
      const bool black = perspective == P_BLACK || (perspective != P_WHITE && pla == P_BLACK);
      const bool lz = args.lz && !args.kata;
      ostringstream out;
      if(!lz && !args.kata)
        out << std::showpoint; // Sabaki expects a decimal point.

      int written = 0;
      for(const AnalysisData& data : buf) {
        if(written >= args.maxMoves)
          break;
        // Focus moves can have child visits without root edge visits.
        if(data.childVisits == 0 && written >= args.minMoves)
          continue;
        if(written++ > 0)
          out << " ";

        double winrate = 0.5 * (1.0 + data.winLossValue);
        double lcb = PlayUtils::getHackedLCBForWinrate(search,data,pla);
        if(black) {
          winrate = 1.0 - winrate;
          lcb = 1.0 - lcb;
        }
        out << "info move " << Location::toString(data.move,board);
        out << " visits " << data.numVisits;
        if(lz) {
          out << " winrate " << round(winrate * 10000.0);
          out << " prior " << round(data.policyPrior * 10000.0);
          out << " lcb " << round(lcb * 10000.0);
        }
        else {
          double drawrate = 100.0 * data.noResultValue;
          out << " childVisits " << data.childVisits;
          out << " utility " << (black ? -data.utility : data.utility);
          out << " winrate " << winrate;
          out << " scoreMean " << drawrate;
          out << " scoreStdev " << 0.0f;
          out << " scoreLead " << drawrate;
          out << " prior " << data.policyPrior;
          out << " lcb " << lcb;
          out << " utilityLcb " << (black ? -data.lcb : data.lcb);
          out << " weight " << data.weightSum;
          out << " childWeight " << data.childWeightSum;
          if(data.isSymmetryOf != Board::NULL_LOC)
            out << " isSymmetryOf " << Location::toString(data.isSymmetryOf,board);
        }
        writeAnalysisPV(out,data,board,args);
      }
      if(written > 0)
        cout << out.str() << endl;
    };
  }

  void prepareSearch(double wideRootNoise, const AnalyzeArgs& args) {
    if(params.playoutDoublingAdvantage != staticPlayoutDoublingAdvantage || params.wideRootNoise != wideRootNoise) {
      params.playoutDoublingAdvantage = staticPlayoutDoublingAdvantage;
      params.wideRootNoise = wideRootNoise;
      bot->setParams(params);
    }
    bot->setAvoidMoveUntilByLoc(args.avoidMoveUntilByLocBlack,args.avoidMoveUntilByLocWhite);
    bot->setRootFocus(args.focusMoves,args.focusWeights,args.focusProb);
  }

  void genMove(
    Player pla, Logger& logger, const GenmoveArgs& gargs, bool playChosenMove,
    string& response, bool& responseIsError, bool& maybeStartPondering,
    AnalyzeArgs args
  ) {
    ClockTimer timer;

    response = "";
    responseIsError = false;
    maybeStartPondering = false;

    nnEval->clearStats();
    TimeControls tc = pla == P_BLACK ? bTimeControls : wTimeControls;

    prepareSearch(genmoveWideRootNoise,args);

    //Play faster when winning
    double searchFactor = PlayUtils::getSearchFactor(gargs.searchFactorWhenWinningThreshold,gargs.searchFactorWhenWinning,params,recentWinLossValues,pla);
    lastSearchFactor = searchFactor;

    Loc moveLoc;
    if(args.analyzing) {
      std::function<void(const Search* search)> callback = getAnalyzeCallback(pla,args);
      moveLoc = bot->genMoveSynchronousAnalyze(pla, tc, searchFactor, args.secondsPerReport, args.secondsPerReport, callback);
      //Make sure callback happens at least once
      callback(bot->getSearch());
    }
    else {
      moveLoc = bot->genMoveSynchronous(pla,tc,searchFactor);
    }

    bool isLegal = bot->isLegalStrict(moveLoc,pla);
    if(moveLoc == Board::NULL_LOC || !isLegal) {
      responseIsError = true;
      response = "genmove returned null location or illegal move";
      ostringstream sout;
      sout << "genmove null location or illegal move!?!" << "\n";
      sout << bot->getRootBoard() << "\n";
      sout << "Pla: " << PlayerIO::playerToString(pla) << "\n";
      sout << "MoveLoc: " << Location::toString(moveLoc,bot->getRootBoard()) << "\n";
      logger.write(sout.str());
      genmoveTimeSum += timer.getSeconds();
      return;
    }

    ReportedSearchValues values;
    double winLossValue;
    {
      values = bot->getSearch()->getRootValuesRequireSuccess();
      winLossValue = values.winLossValue;
    }

    //Record data for resignation or adjusting handicap behavior ------------------------
    recentWinLossValues.push_back(winLossValue);

    //Decide whether we should resign---------------------
    bool resigned = gargs.allowResignation && PlayUtils::shouldResign(
      pla,recentWinLossValues,
      gargs.resignThreshold,gargs.resignConsecTurns
    );

    //Snapshot the time NOW - all meaningful play-related computation time is done, the rest is just
    //output of various things.
    double timeTaken = timer.getSeconds();
    genmoveTimeSum += timeTaken;

    //Chatting and logging ----------------------------

    if(gargs.ogsChatToStderr) {
      int64_t visits = bot->getSearch()->getRootVisits();
      double winrate = 0.5 * (1.0 + (values.winValue - values.lossValue));
      double drawrate = 100.0 * values.noResultValue;
      //Print winrate from desired perspective
      if(perspective == P_BLACK || (perspective != P_BLACK && perspective != P_WHITE && pla == P_BLACK)) {
        winrate = 1.0 - winrate;
      }
      cerr << "CHAT:"
           << "Visits " << visits << " Winrate " << Global::strprintf("%.2f%%", winrate * 100.0) << " Drawrate "
           << Global::strprintf("%.2f%%", drawrate);
      if(params.playoutDoublingAdvantage != 0.0) {
        cerr << Global::strprintf(
          " (PDA %.2f)",
          bot->getSearch()->getRootPla() == getOpp(params.playoutDoublingAdvantagePla) ?
          -params.playoutDoublingAdvantage : params.playoutDoublingAdvantage);
      }
      cerr << " PV ";
      bot->getSearch()->printPVForMove(cerr,bot->getSearch()->rootNode, moveLoc, analysisPVLen);
      cerr << endl;
    }

    if(gargs.logSearchInfo) {
      ostringstream sout;
      PlayUtils::printGenmoveLog(sout,bot->getSearch(),nnEval,moveLoc,timeTaken,perspective);
      logger.write(sout.str());
    }
    if(gargs.debug) {
      PlayUtils::printGenmoveLog(cerr,bot->getSearch(),nnEval,moveLoc,timeTaken,perspective);
    }

    //Actual reporting of chosen move---------------------
    if(resigned)
      response = "resign";
    else
      response = Location::toString(moveLoc,bot->getRootBoard());

    if(!resigned && moveLoc != Board::NULL_LOC && isLegal && playChosenMove) {
      bool suc = play(moveLoc,pla);
      assert(suc);
      (void)suc; //Avoid warning when asserts are off

      maybeStartPondering = true;
    }

    if(args.analyzing) {
      response = "play " + response;
    }

    return;
  }

  void clearCache() {
    bot->clearSearch();
    nnEval->clearCache();
  }

  void analyze(Player pla, const AnalyzeArgs& args) {
    assert(args.analyzing);
    prepareSearch(analysisWideRootNoise,args);
    auto callback = getAnalyzeCallback(pla,args);
    double searchFactor = 1e40; //go basically forever
    bot->analyzeAsync(pla, searchFactor, args.secondsPerReport, args.secondsPerReport, callback);
  }

  std::shared_ptr<NNOutput> evaluateRawNN(const Board& board, const BoardHistory& hist, Player pla, int symmetry) const {
    return nnEval->evaluateRaw(board,hist,pla,symmetry,params.playoutDoublingAdvantagePla,staticPlayoutDoublingAdvantage);
  }

  string rawNN(int whichSymmetry) {
    if(nnEval == NULL)
      return "";
    ostringstream out;

    const Board& board = bot->getRootBoard();
    for(int symmetry = 0; symmetry < SymmetryHelpers::numSymmetries(board.shape); symmetry++) {
      if(whichSymmetry == NNInputs::SYMMETRY_ALL || whichSymmetry == symmetry) {
        auto nnOutput = evaluateRawNN(board,bot->getRootHist(),bot->getRootPla(),symmetry);
        out << "symmetry " << symmetry << endl;
        out << "whiteWin " << Global::strprintf("%.6f",nnOutput->whiteWinProb) << endl;
        out << "whiteLoss " << Global::strprintf("%.6f",nnOutput->whiteLossProb) << endl;
        out << "noResult " << Global::strprintf("%.6f",nnOutput->whiteNoResultProb) << endl;
        out << "varTimeLeft " << Global::strprintf("%.3f",nnOutput->varTimeLeft) << endl;
        out << "shorttermWinlossError " << Global::strprintf("%.3f",nnOutput->shorttermWinlossError) << endl;

        printRawPolicy(out,board,nnOutput.get());
        out << endl;
      }
    }

    return Global::trim(out.str());
  }

};
