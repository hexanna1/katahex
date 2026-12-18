template<typename T>
static void transposeSquarePlanes(T* data, int channels, int size) {
  for(int c = 0; c < channels; c++) {
    T* plane = data + c * size * size;
    for(int y = 0; y < size; y++)
      for(int x = 0; x < y; x++)
        std::swap(plane[y * size + x],plane[x * size + y]);
  }
}

static const int POLICY_TARGET_NUM_CHANNELS = 2;
static const int GLOBAL_TARGET_NUM_CHANNELS = 64;
static const int VALUE_SPATIAL_TARGET_NUM_CHANNELS = 5;

TrainingWriteBuffers::TrainingWriteBuffers(int maxRws, int xLen, int yLen)
  :maxRows(maxRws),
   dataXLen(xLen),
   dataYLen(yLen),
   packedBoardArea((xLen*yLen + 7)/8),
   curRows(0),
   binaryInputNCHWUnpacked(NativeTensor::NUM_SPATIAL_FEATURES * xLen * yLen),
   binaryInputNCHWPacked({maxRws, NativeTensor::NUM_SPATIAL_FEATURES, packedBoardArea}),
   globalInputNC({maxRws, NativeTensor::NUM_GLOBAL_FEATURES}),
   policyTargetsNCMove({maxRws, POLICY_TARGET_NUM_CHANNELS, NNPos::getPolicySize(xLen,yLen)}),
   globalTargetsNC({maxRws, GLOBAL_TARGET_NUM_CHANNELS}),
   scoreDistrN({maxRws, xLen * yLen * 2 + NNPos::EXTRA_SCORE_DISTR_RADIUS * 2}),
   valueTargetsNCHW({maxRws, VALUE_SPATIAL_TARGET_NUM_CHANNELS, yLen, xLen})
{}

void TrainingWriteBuffers::addRow(
  const Board& board, const BoardHistory& hist, Player nextPlayer,
  const SearchTargets& targets, const SearchTargets* nextTargets,
  const ValueTargets* whiteValues, int numValues,
  bool isSidePosition,
  int numNeuralNetsBehindLatest,
  const FinishedGameData& data,
  Rand& rand
) {
  int posArea = dataXLen*dataYLen;
  assert(data.hasFullData);
  assert(curRows < maxRows);

  {
    MiscNNInputParams nnInputParams;
    nnInputParams.policyLocalFocusDist = data.policyLocalFocusDist;
    nnInputParams.policyLocalFocusPow = data.policyLocalFocusPow;
    //Note: this is coordinated with the fact that selfplay does not use this feature on side positions
    if(!isSidePosition)
      nnInputParams.playoutDoublingAdvantage = getOpp(nextPlayer) == data.playoutDoublingAdvantagePla ? -data.playoutDoublingAdvantage : data.playoutDoublingAdvantage;

    float* rowBin = binaryInputNCHWUnpacked.data();
    float* rowGlobal = globalInputNC.data + curRows * NativeTensor::NUM_GLOBAL_FEATURES;
    NNInputs::fillRow(board,hist,nextPlayer,nnInputParams,dataXLen,dataYLen,false,rowBin,rowGlobal);

    if(board.shape == BoardShape::Hex && nextPlayer == C_WHITE)
      transposeSquarePlanes(rowBin,NativeTensor::NUM_SPATIAL_FEATURES,dataXLen);

    //Pack bools bitwise into uint8_t
    uint8_t* rowBinPacked = binaryInputNCHWPacked.data + curRows * NativeTensor::NUM_SPATIAL_FEATURES * packedBoardArea;
    for(int c = 0; c<NativeTensor::NUM_SPATIAL_FEATURES; c++)
      packBits(rowBin + c * posArea, posArea, rowBinPacked + c * packedBoardArea);
  }

  //Vector for global targets and metadata
  float* rowGlobal = globalTargetsNC.data + curRows * GLOBAL_TARGET_NUM_CHANNELS;

  std::fill_n(rowGlobal,GLOBAL_TARGET_NUM_CHANNELS,0.0f);
  rowGlobal[25] = 1.0f;

  //Fill policy
  int policySize = NNPos::getPolicySize(dataXLen,dataYLen);
  int16_t* rowPolicy = policyTargetsNCMove.data + curRows * POLICY_TARGET_NUM_CHANNELS * policySize;

  fillPolicyTargets(
    &targets.policy,nextTargets ? &nextTargets->policy : nullptr,policySize,dataXLen,dataYLen,board.x_size,rowPolicy,rowGlobal
  );

  if(board.shape == BoardShape::Hex && nextPlayer == C_WHITE) {
    for(int i = 0; i < POLICY_TARGET_NUM_CHANNELS; i++)
      transposeSquarePlanes(rowPolicy+i*policySize,1,dataXLen);
  }

  fillValueTargets(whiteValues,numValues,nextPlayer,board.playableArea(),rowGlobal);
  rowGlobal[30] = (float)targets.policySurprise;
  rowGlobal[31] = (float)targets.policyEntropy;
  rowGlobal[32] = (float)targets.searchEntropy;

  fillRowMetadata(
    rowGlobal,rand,data.gameHash,!data.changedNeuralNets.empty(),numNeuralNetsBehindLatest,
    (int)hist.moveHistory.size(),data.hitTurnLimit,data.startHist,data.mode,hist,nextPlayer,
    targets.nnRawStats,targets.unreducedNumVisits
  );
  rowGlobal[48] = 1.0f; // Area scoring
  rowGlobal[63] = 1.0f;

  int scoreDistrLen = posArea*2 + NNPos::EXTRA_SCORE_DISTR_RADIUS*2;
  std::fill_n(scoreDistrN.data + curRows * scoreDistrLen,scoreDistrLen,0);
  int spatialSize = VALUE_SPATIAL_TARGET_NUM_CHANNELS * posArea;
  int8_t* spatial = valueTargetsNCHW.data + curRows * spatialSize;
  std::fill_n(spatial,spatialSize,0);
  if(!isSidePosition) {
    rowGlobal[33] = 1.0f;
    // Replay only the moves needed for the two future planes, stopping at the final position.
    Board future = board;
    size_t start = hist.moveHistory.size();
    size_t turn = start;
    int8_t* plane = spatial + 2 * posArea;
    for(size_t offset : {8,32}) {
      while(turn < start + offset && turn < data.endHist.moveHistory.size()) {
        const Move& move = data.endHist.moveHistory[turn++];
        future.playMoveAssumeLegal(move.loc,move.pla);
      }
      for(int y = 0; y<board.y_size; y++) {
        for(int x = 0; x<board.x_size; x++) {
          Color color = future.colors[Location::getLoc(x,y,board.x_size)];
          int pos = NNPos::xyToPos(x,y,dataXLen);
          if(color == nextPlayer) plane[pos] = 1;
          else if(color == getOpp(nextPlayer)) plane[pos] = -1;
        }
      }
      plane += posArea;
    }
    if(board.shape == BoardShape::Hex && nextPlayer == C_WHITE)
      transposeSquarePlanes(spatial + 2 * posArea,2,dataXLen);
  }
  curRows++;
}

TrainingDataWriter::TrainingDataWriter(const string& outDir, int maxRowsPerFile, double firstFileMinRandProp, int dataXLen, int dataYLen, const string& randSeed)
  : TrainingDataWriter(outDir,NULL,maxRowsPerFile,firstFileMinRandProp,dataXLen,dataYLen,1,randSeed)
{}
TrainingDataWriter::TrainingDataWriter(ostream* dbgOut, int maxRowsPerFile, double firstFileMinRandProp, int dataXLen, int dataYLen, int onlyEvery, const string& randSeed)
  : TrainingDataWriter(string(),dbgOut,maxRowsPerFile,firstFileMinRandProp,dataXLen,dataYLen,onlyEvery,randSeed)
{}

TrainingDataWriter::TrainingDataWriter(const string& outDir, ostream* dbgOut, int maxRowsPerFile, double firstFileMinRandProp, int dataXLen, int dataYLen, int onlyEvery, const string& randSeed)
  :outputDir(outDir),rand(randSeed),writeBuffers(maxRowsPerFile,dataXLen,dataYLen),
   debugOut(dbgOut),debugOnlyWriteEvery(onlyEvery),rowCount(0)
{
  isFirstFile = true;
  firstFileMaxRows = firstFileRows(maxRowsPerFile,firstFileMinRandProp,rand);
}

void TrainingDataWriter::writeGame(const FinishedGameData& data) {
  int numMoves = (int)(data.endHist.moveHistory.size() - data.startHist.moveHistory.size());
  assert(numMoves >= 0);
  assert(data.startHist.moveHistory.size() <= data.endHist.moveHistory.size());
  assert(data.endHist.moveHistory.size() <= 100000000);
  assert(data.targetsByTurn.size() == numMoves);
  assert(data.whiteValueTargetsByTurn.size() == numMoves+1);

  //Some sanity checks
  #ifndef NDEBUG
  {
    const ValueTargets& lastTargets = data.whiteValueTargetsByTurn[data.whiteValueTargetsByTurn.size()-1];
    if(!data.endHist.isGameFinished)
      assert(data.hitTurnLimit);
    else if(data.endHist.winner == P_BLACK)
      assert(lastTargets.win == 0.0f && lastTargets.loss == 1.0f && lastTargets.noResult == 0.0f);
    else if(data.endHist.winner == P_WHITE)
      assert(lastTargets.win == 1.0f && lastTargets.loss == 0.0f && lastTargets.noResult == 0.0f);
    else
      assert(lastTargets.noResult == 1.0f);
  }
  #endif

  // Keep fractional sampling interleaved with the random draws made while writing each row.
  auto writeRows = [&](double weight, auto emit) {
    for(; weight > 0.0; weight -= 1.0) {
      if(weight < 1.0 && !rand.nextBool(weight))
        continue;
      if(debugOut == NULL || rowCount.load(std::memory_order_relaxed) % debugOnlyWriteEvery == 0) {
        emit();
        writeAndClearIfFull();
      }
      rowCount.fetch_add(1, std::memory_order_relaxed);
    }
  };

  Board board = data.startBoard;
  BoardHistory hist = data.startHist;
  Player nextPlayer = data.startPla;
  size_t changes = 0;
  for(int i = 0; i<numMoves; i++) {
    size_t turn = hist.moveHistory.size();
    while(changes < data.changedNeuralNets.size() && data.changedNeuralNets[changes].turnIdx <= turn)
      changes++;
    const SearchTargets& targets = data.targetsByTurn[i];
    writeRows(targets.targetWeight,[&]() {
      const SearchTargets* next = i+1 < numMoves ? &data.targetsByTurn[i+1] : nullptr;
      writeBuffers.addRow(
        board,hist,nextPlayer,targets,next,data.whiteValueTargetsByTurn.data()+i,numMoves+1-i,
        false,(int)(data.changedNeuralNets.size()-changes),data,rand
      );
    });

    const Move& move = data.endHist.moveHistory[turn];
    assert(move.pla == nextPlayer);
    assert(hist.isLegal(board,move.loc,move.pla));
    hist.makeBoardMoveAssumeLegal(board,move.loc,move.pla);
    nextPlayer = getOpp(nextPlayer);
  }

  for(const auto& sp : data.sidePositions) {
    writeRows(sp->targets.targetWeight,[&]() {
      assert(sp->hist.moveHistory.size() >= data.startHist.moveHistory.size());
      writeBuffers.addRow(
        sp->board,sp->hist,sp->pla,sp->targets,nullptr,&sp->whiteValueTargets,1,
        true,(int)data.changedNeuralNets.size()-sp->numNeuralNetChangesSoFar,data,rand
      );
    });
  }
}
