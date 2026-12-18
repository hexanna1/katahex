GameInitializer::GameInitializer(ConfigParser& cfg, Logger& logger, const std::optional<string>& randSeed)
  :rand(randSeed ? Rand(*randSeed) : Rand())
{
  boardShape = Setup::loadBoardShape(cfg);
  logger.write("Using board shape " + BoardShapeIO::toString(boardShape));

  for(int size : cfg.getInts("bSizes", 2, Board::MAX_LEN))
    allowedBSizes.emplace_back(size,size);
  allowedBSizeRelProbs = cfg.getDoubles("bSizeRelProbs",0.0,1e100);

  allowRectangleProb = cfg.contains("allowRectangleProb") ? cfg.getDouble("allowRectangleProb",0.0,1.0) : 0.0;
  if(allowRectangleProb > 0.0 && boardShape != BoardShape::Hex)
    throw IOError("allowRectangleProb is not supported for " + BoardShapeIO::toString(boardShape) + " boardShape in " + cfg.getFileName());

  loadStartAndHintPositions(cfg,logger);

  if(allowedBSizes.size() <= 0)
    throw IOError("bSizes must have at least one value in " + cfg.getFileName());
  if(allowedBSizes.size() != allowedBSizeRelProbs.size())
    throw IOError("bSizes and bSizeRelProbs must have same number of values in " + cfg.getFileName());
  for(const auto& size : allowedBSizes) {
    int bSize = size.first;
    if(!Board::isValidSizeForShape(bSize, bSize, boardShape))
      throw IOError("bSize " + Global::intToString(bSize) + " is not valid for boardShape " + BoardShapeIO::toString(boardShape) + " in " + cfg.getFileName());
  }

  setBoardSizeLimits();

  noResultRandRadius = cfg.contains("noResultRandRadius") ? cfg.getDouble("noResultRandRadius", 0.0, 1.0) : 0.0;
  policyLocalFocusProb = cfg.contains("policyLocalFocusProb") ? cfg.getDouble("policyLocalFocusProb", 0.0, 1.0) : 0.0;
  policyLocalFocusPowAvg = cfg.contains("policyLocalFocusPowAvg") ? cfg.getDouble("policyLocalFocusPowAvg", 0.01, 3.0) : 0.2;
  policyLocalFocusDistAvg = cfg.contains("policyLocalFocusDistAvg") ? cfg.getDouble("policyLocalFocusDistAvg", 1.0, 50.0) : 5.0;
  policyLocalFocusPowStdev = cfg.contains("policyLocalFocusPowStdev") ? cfg.getDouble("policyLocalFocusPowStdev", 0.0, 3.0) : 0.5;
  policyLocalFocusDistStdev = cfg.contains("policyLocalFocusDistStdev") ? cfg.getDouble("policyLocalFocusDistStdev", 0.0, 3.0) : 0.5;
}

void GameInitializer::createGame(
  Board& board, Player& pla, BoardHistory& hist, SearchParams& params,
  const PlaySettings& playSettings, OtherGameProperties& otherGameProps,
  const Sgf::PositionSample* startPosSample
) {
  lock_guard<std::mutex> lock(createGameMutex);
  initializePosition(board,pla,hist,playSettings,otherGameProps,startPosSample);
  if(!playSettings.forSelfPlay) {
    if(noResultRandRadius != 0.0)
      throw StringError("GameInitializer::createGame called in a mode that doesn't support specifying noResultRandRadius");
    return;
  }

  if(noResultRandRadius > 1e-30) {
    double mean = params.noResultUtilityForWhite;
    if(mean < -1.0 || mean > 1.0)
      throw StringError("GameInitializer: params.noResultUtilityForWhite not within [-1,1]: " + Global::doubleToString(mean));
    params.noResultUtilityForWhite = mean + noResultRandRadius * (rand.nextDouble() * 2 - 1);
    while(params.noResultUtilityForWhite < -1.0 || params.noResultUtilityForWhite > 1.0)
      params.noResultUtilityForWhite = mean + noResultRandRadius * (rand.nextDouble() * 2 - 1);
  }
  if(rand.nextBool(policyLocalFocusProb)) {
    params.policyLocalFocusPow =
      2 * rand.nextDouble() * exp(log(policyLocalFocusPowAvg) + policyLocalFocusPowStdev * rand.nextGaussianTruncated(2.0));
    assert(params.policyLocalFocusPow < 10);
    params.policyLocalFocusDist = exp(log(policyLocalFocusDistAvg) + policyLocalFocusDistStdev * rand.nextGaussianTruncated(2.0));
    assert(params.policyLocalFocusDist < 100);
  } else
    params.policyLocalFocusPow = 0;
}

void GameInitializer::initializePosition(
  Board& board, Player& pla, BoardHistory& hist,
  const PlaySettings& playSettings,
  OtherGameProperties& otherGameProps,
  const Sgf::PositionSample* startPosSample
) {
  otherGameProps.hasCompleteOpening = !playSettings.forSelfPlay && startPosSample != nullptr;

  int xSizeIdx = rand.nextUInt(allowedBSizeRelProbs.data(),allowedBSizeRelProbs.size());
  int ySizeIdx = xSizeIdx;
  if(allowRectangleProb > 0 && rand.nextBool(allowRectangleProb))
    ySizeIdx = rand.nextUInt(allowedBSizeRelProbs.data(),allowedBSizeRelProbs.size());

  const Sgf::PositionSample* posSample = startPosSample != NULL ? startPosSample : sampleStartOrHint();
  if(posSample != NULL) {
    const Sgf::PositionSample& startPos = *posSample;
    board = startPos.board;
    pla = startPos.nextPla;
    hist.clear(board,pla,Rules());
    hist.setInitialTurnNumber(startPos.initialTurnNumber);
    Loc hintLoc = startPos.hintLoc;
    testAssert(startPos.moves.size() < 0xFFFFFF);
    for(size_t i = 0; i<startPos.moves.size(); i++) {
      bool isLegal = hist.isLegal(board,startPos.moves[i].loc,startPos.moves[i].pla);
      if(!isLegal) {
        //If we stop due to illegality, it doesn't make sense to still use the hintLoc
        hintLoc = Board::NULL_LOC;
        break;
      }
      hist.makeBoardMoveAssumeLegal(board,startPos.moves[i].loc,startPos.moves[i].pla);
      pla = getOpp(startPos.moves[i].pla);
    }

    otherGameProps.isSgfPos = hintLoc == Board::NULL_LOC;
    otherGameProps.hintLoc = hintLoc;
    otherGameProps.hintTurn = (int)hist.moveHistory.size();
    otherGameProps.hintPosHash = board.pos_hash;
  }
  else {
    int xSize = allowedBSizes[xSizeIdx].first;
    int ySize = allowedBSizes[ySizeIdx].second;

    board = Board(xSize,ySize,boardShape);
    pla = P_BLACK;
    hist.clear(board,pla,Rules());

    otherGameProps.isSgfPos = false;
    otherGameProps.hintLoc = Board::NULL_LOC;
    otherGameProps.hintTurn = -1;
  }

  chooseAsymmetricPlayouts(playSettings.normalAsymmetricPlayoutProb,playSettings.maxAsymmetricRatio,false,rand,otherGameProps);
}
