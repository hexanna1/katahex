#include "../game/randomopening.h"
#include "../core/rand.h"
#include "../neuralnet/nneval.h"
#include "../program/playutils.h"

using namespace std;

static double openingBalance(NNEvaluator& whiteEval, const Board& board, const BoardHistory& hist, double power) {
  NNResultBuf buf;
  whiteEval.evaluate(board,hist,P_WHITE,MiscNNInputParams(),buf,false);
  double winrate = buf.result->whiteWinProb;
  double bias = 2 * winrate - 1;
  return pow(1 - bias * bias,power);
}

static Loc sampleFirstMove(const Board& board, const BoardHistory& hist, Player pla, Rand& rand) {
  for(int attempt = 0; ; attempt++) {
    int x = rand.nextUInt(board.x_size);
    int y = rand.nextUInt(board.y_size);
    Loc loc = Location::getLoc(x,y,board.x_size);
    if(hist.isLegal(board,loc,pla))
      return loc;
    if(attempt == 999 && board.shape != BoardShape::Hex)
      return PlayUtils::chooseRandomLegalMove(board,hist,pla,rand,Board::PASS_LOC);
  }
}

void RandomOpening::initializeBalancedRandomOpening(
  NNEvaluator& whiteEval, Board& board, BoardHistory& hist, Player& nextPlayer, Rand& gameRand, bool forSelfplay
) {
  if(!gameRand.nextBool(forSelfplay ? 0.98 : 1.0))
    return;
  if(board.numStonesOnBoard() == board.playableArea())
    return;

  const double minAcceptRate = forSelfplay ? 0.005 : 0.001;
  while(true) {
    Loc move = sampleFirstMove(board,hist,nextPlayer,gameRand);
    if(move == Board::NULL_LOC)
      return;
    Board trial(board);
    BoardHistory trialHist(hist);
    trialHist.makeBoardMoveAssumeLegal(trial,move,board.shape == BoardShape::Hex ? nextPlayer : P_BLACK);
    double balance = openingBalance(whiteEval,trial,trialHist,forSelfplay ? 6.0 : 20.0);
    if(gameRand.nextBool(max(balance,minAcceptRate))) {
      hist.makeBoardMoveAssumeLegal(board,move,nextPlayer);
      nextPlayer = getOpp(nextPlayer);
      return;
    }
  }
}

void RandomOpening::initializeCompletelyRandomOpening(
  Board& board, BoardHistory& hist, Player& nextPlayer, Rand& gameRand, double areaPropAvg
) {
  double prob = min(gameRand.nextExponential() * areaPropAvg,0.5);
  for(int x = 0; x < board.x_size; x++) {
    for(int y = 0; y < board.y_size; y++) {
      Loc loc = Location::getLoc(x,y,board.x_size);
      if(board.colors[loc] == C_EMPTY) {
        double r = gameRand.nextDouble();
        if(r < 2 * prob)
          board.setStone(loc,r < prob ? C_BLACK : C_WHITE);
      }
    }
  }
  nextPlayer = gameRand.nextBool(0.5) ? P_BLACK : P_WHITE;
  hist.clear(board,nextPlayer,Rules());
}

static Loc sampleTemplatePoint(const Board& board, Rand& rand) {
  constexpr int shape = 6;
  const double yMean = 1.6 * sqrt(board.x_size);
  for(int attempt = 0; attempt < 4096; attempt++) {
    double sum = 0;
    for(int i = 0; i < shape; i++)
      sum += rand.nextExponential();
    int y = (int)(yMean * sum / shape);
    if(y >= board.y_size)
      continue;
    Loc loc = Location::getLoc(rand.nextUInt(board.x_size),board.y_size-1-y,board.x_size);
    if(board.colors[loc] == C_EMPTY)
      return loc;
  }

  // A supplied position may leave only points far out in the tail. Sample
  // the same distribution conditional on an empty point. The sum above is
  // Erlang(shape,1), so each row's mass is the difference of two tail probabilities.
  double weights[Board::MAX_ARR_SIZE] = {};
  double tail = 1.0;
  for(int y = 0; y < board.y_size; y++) {
    double t = (y+1) * shape / yMean;
    double term = 1.0, sum = 1.0;
    for(int k = 1; k < shape; k++) {
      term *= t / k;
      sum += term;
    }
    double nextTail = exp(-t) * sum;
    for(int x = 0; x < board.x_size; x++) {
      Loc loc = Location::getLoc(x,board.y_size-1-y,board.x_size);
      if(board.colors[loc] == C_EMPTY)
        weights[loc] = tail - nextTail;
    }
    tail = nextTail;
  }
  return (Loc)rand.nextUInt(weights,Board::MAX_ARR_SIZE);
}

static void placeBalancedWhiteStone(NNEvaluator& whiteEval, Board& board, Rand& rand) {
  while(true) {
    Loc loc = sampleTemplatePoint(board,rand);
    Board trial(board);
    trial.setStone(loc,C_WHITE);
    BoardHistory trialHist(trial,P_WHITE,Rules());
    double balance = openingBalance(whiteEval,trial,trialHist,2.0);
    if(rand.nextBool(min(balance + 0.03,1.0))) {
      board.setStone(loc,C_WHITE);
      return;
    }
  }
}

void RandomOpening::initializeSpecialOpening(
  NNEvaluator& whiteEval, Board& board, BoardHistory& hist, Player& nextPlayer, Rand& gameRand
) {
  if(board.shape != BoardShape::Hex)
    return initializeCompletelyRandomOpening(board,hist,nextPlayer,gameRand,0.01);

  const int w = board.x_size;
  const int h = board.y_size;
  auto place = [&](int x, int y, Color color) {
    board.setStone(Location::getLoc(x,y,w),color);
  };

  int r = gameRand.nextUInt(100);
  if(r < 10) { // Gale's game
    for(int x = 0; x < w; x++)
      for(int y = 0; y < h; y++)
        if(x % 2 != y % 2)
          place(x,y,x % 2 == 0 ? C_BLACK : C_WHITE);
    return initializeCompletelyRandomOpening(board,hist,nextPlayer,gameRand,0.02);
  }
  if(r < 40) { // Transfinite opening
    for(int x = 1; x < w; x++) place(x,0,C_BLACK);
    for(int y = 0; y < h-1; y++) place(w-1,y,C_BLACK);
    for(int x = 1; x < w; x++) place(x,h-1,C_WHITE);
    for(int y = 0; y < h-1; y++) place(0,y,C_WHITE);
    place(0,h-1,C_BLACK);
    place(1,h-2,C_BLACK);
    nextPlayer = gameRand.nextBool(0.2) ? P_BLACK : P_WHITE;
  }
  else if(w >= 13 && h >= 4 && r < 60) { // Infinite template problem
    Board original(board);
    for(int y = 0; y < h-1; y++) place(w-1,y,C_BLACK);
    for(int y = 0; y < h-1; y++) place(0,y,C_BLACK);
    for(int x = 2; x < w; x++) place(x,h-1,C_WHITE);
    for(int x = 0; x < 3; x++) place(x,h-1-x,C_WHITE);
    place(1,h-1,C_BLACK);
    place(2,h-2,C_BLACK);
    if(gameRand.nextBool(0.5)) {
      place(4,h-3,C_WHITE);
      place(4,h-4,C_WHITE);
      place(3,h-2,C_BLACK);
      place(4,h-2,C_BLACK);
    }
    // A supplied position can already occupy the entire interior. Keep that
    // position and its history if the template leaves no room for White.
    if(board.numStonesOnBoard() == board.playableArea()) {
      board = original;
      return;
    }
    placeBalancedWhiteStone(whiteEval,board,gameRand);
    nextPlayer = P_WHITE;
  }
  else if(w >= 25 && h >= 11 && r < 80) { // Tenth-row template
    constexpr int row = 10;
    for(int x = 0; x < row; x++) place(x,h-x-2,C_WHITE);
    for(int x = row; x < w; x++) place(x,h-row-1,C_WHITE);
    for(int y = 0; y <= h-row; y++) place((w+row-2)/2,y,C_BLACK);
    nextPlayer = P_WHITE;
  }
  else { // Rotated normal board
    for(int y = 0; y < h-1; y++) place(0,y,C_BLACK);
    for(int x = 0; x < w-1; x++) place(x,h-1,C_WHITE);
    for(int y = 1; y < h; y++) place(w-1,y,C_BLACK);
    for(int x = 1; x < w; x++) place(x,0,C_WHITE);
    return initializeCompletelyRandomOpening(board,hist,nextPlayer,gameRand,0.005);
  }
  hist.clear(board,nextPlayer,Rules());
}
