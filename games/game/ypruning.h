#ifndef GAME_YPRUNING_H_
#define GAME_YPRUNING_H_

#include "../game/board.h"

namespace YPruning {
  // Y-family local inferior-move certificate for an empty playable cell.
  bool isDeadOrCaptured(const Board& board, Loc loc);
}

#endif
