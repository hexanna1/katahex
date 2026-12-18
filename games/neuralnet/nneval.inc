string NNEvaluator::getInternalModelName() const {
  if(!loadedModel)
    return "random";
  else
    return NeuralNet::getModelName(loadedModel.get());
}
int NNEvaluator::getNumGpus() const {
  const std::set<int> gpuIdxs(gpuIdxByServerThread.begin(),gpuIdxByServerThread.end());
  return (int)gpuIdxs.size();
}

void NNEvaluator::killServerThreads() {
  //Workers drain accepted requests before exiting, including the last batch's notification.
  queryQueue.setReadOnly();

  for(auto& thread : serverThreads)
    thread.join();
  serverThreads.clear();

  assert(numOngoingEvals == 0);
}

std::shared_ptr<NNOutput> NNEvaluator::evaluateRaw(
  const Board& board, const BoardHistory& hist, Player pla, int symmetry,
  Player advantagePla, double playoutDoublingAdvantage
) {
  MiscNNInputParams input;
  input.playoutDoublingAdvantage =
    (advantagePla == C_EMPTY || advantagePla == pla) ? playoutDoublingAdvantage : -playoutDoublingAdvantage;
  input.symmetry = symmetry;
  NNResultBuf buf;
  evaluate(board,hist,pla,input,buf,true);
  return std::move(buf.result);
}

void NNEvaluator::evaluateBatch(ComputeHandle* gpuHandle, const vector<NNResultBuf*>& resultBufs, Rand& rand) {
  // The worker owns each row until it publishes hasResult under resultMutex.
  for(NNResultBuf* row : resultBufs) {
    row->result = std::make_shared<NNOutput>();
    row->result->nnXLen = nnXLen;
    row->result->nnYLen = nnYLen;
  }

  if(debugSkipNeuralNet) {
    for(NNResultBuf* resultBuf : resultBufs) {
      int boardXSize = resultBuf->boardXSizeForServer;
      int boardYSize = resultBuf->boardYSizeForServer;
      fillRandomPolicy(resultBuf->result->policyProbs,rand,boardXSize,boardYSize,nnXLen,nnYLen);

      //These aren't really probabilities. Win/Loss/NoResult will get softmaxed later
      double whiteWinProb = 0.0 + rand.nextGaussian() * 0.20;
      double whiteLossProb = 0.0 + rand.nextGaussian() * 0.20;
      double whiteNoResultProb = 0.0 + rand.nextGaussian() * 0.20;
      double varTimeLeft = 0.5 * boardXSize * boardYSize;
      resultBuf->result->whiteWinProb = (float)whiteWinProb;
      resultBuf->result->whiteLossProb = (float)whiteLossProb;
      resultBuf->result->whiteNoResultProb = (float)whiteNoResultProb;
      resultBuf->result->varTimeLeft = (float)varTimeLeft;
      resultBuf->result->shorttermWinlossError = 0.0f;
    }
  }
  else {
    for(NNResultBuf* row : resultBufs) {
      int numSymmetries = SymmetryHelpers::numSymmetries(row->boardShapeForServer);
      if(row->symmetry == NNInputs::SYMMETRY_NOTSPECIFIED) {
        if(currentDoRandomize)
          row->symmetry = rand.nextUInt(numSymmetries);
        else {
          assert(currentDefaultSymmetry >= 0 && currentDefaultSymmetry < numSymmetries);
          row->symmetry = currentDefaultSymmetry;
        }
      }
      if(row->boardShapeForServer == BoardShape::Hex && row->pla == P_WHITE)
        row->symmetry ^= SymmetryHelpers::HEX_TRANSPOSE;
      assert(row->pla == P_BLACK || row->pla == P_WHITE);
    }

    NeuralNet::getOutput(gpuHandle,resultBufs);
  }
}

static void postprocessValue(NNOutput& out, Player nextPlayer) {
  const double winLogit = out.whiteWinProb;
  const double lossLogit = out.whiteLossProb;
  const double noResultLogit = out.whiteNoResultProb;
  const double maxLogit = std::max(std::max(winLogit,lossLogit),noResultLogit);
  double win = exp(winLogit - maxLogit);
  double loss = exp(lossLogit - maxLogit);
  const double noResult = exp(noResultLogit - maxLogit);

  const double sum = win + loss + noResult;
  const double varTimeLeft = softPlus(out.varTimeLeft) * 40.0;
  const double shorttermWinlossError = sqrt(softPlus(out.shorttermWinlossError) * 0.25);
  if(!isfinite(sum) || !isfinite(varTimeLeft) || !isfinite(shorttermWinlossError)) {
    cerr << "Got nonfinite for nneval value" << endl;
    cerr << winLogit << " " << lossLogit << " " << noResultLogit
         << " " << varTimeLeft << " " << shorttermWinlossError << endl;
    throw StringError("Got nonfinite for nneval value");
  }

  //The network reports values from the perspective of the player to move.
  if(nextPlayer == P_BLACK)
    std::swap(win,loss);
  out.whiteWinProb = (float)(win / sum);
  out.whiteLossProb = (float)(loss / sum);
  out.whiteNoResultProb = (float)(noResult / sum);
  out.varTimeLeft = (float)varTimeLeft;
  out.shorttermWinlossError = (float)shorttermWinlossError;
}

static void applyLocalPolicyFocus(float* policy, int nnXLen, const Board& board, const BoardHistory& history, const MiscNNInputParams& nnInputParams) {
  if(nnInputParams.policyLocalFocusPow > 0 && !history.moveHistory.empty() && board.isOnBoard(history.moveHistory.back().loc)) {
    Loc lastMove = history.moveHistory.back().loc;
    int lastMoveX = Location::getX(lastMove, board.x_size);
    int lastMoveY = Location::getY(lastMove, board.x_size);

    double plfDistInv = 1.0 / nnInputParams.policyLocalFocusDist;
    for(int y = 0; y < board.y_size; y++) {
      for(int x = 0; x < board.x_size; x++) {
        double dx = lastMoveX - x;
        double dy = lastMoveY - y;
        double dist = sqrt(dx * dx + dy * dy + dx * dy);//distance on the triangular hex grid
        double factor = -log(1 + dist * plfDistInv);
        factor *= nnInputParams.policyLocalFocusPow;
        int pos = NNPos::xyToPos(x, y, nnXLen);
        policy[pos] += factor;
      }
    }
  }
}
