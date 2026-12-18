#pragma once

#include "../game/boardhistory.h"

class NNEvaluator;
class Rand;

namespace RandomOpening {
  void initializeBalancedRandomOpening(
    NNEvaluator& whiteEval, Board& board, BoardHistory& hist, Player& nextPlayer, Rand& gameRand, bool forSelfplay
  );
  void initializeSpecialOpening(
    NNEvaluator& whiteEval, Board& board, BoardHistory& hist, Player& nextPlayer, Rand& gameRand
  );
  void initializeCompletelyRandomOpening(
    Board& board, BoardHistory& hist, Player& nextPlayer, Rand& gameRand, double areaPropAvg
  );
}
