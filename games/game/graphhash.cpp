#include "../game/graphhash.h"

Hash128 GraphHash::getStateHash(const BoardHistory& hist, Player nextPlayer) {
  const Board& board = hist.getRecentBoard(0);
  Hash128 hash = BoardHistory::getSituationRulesHash(board, hist, nextPlayer);

  // Fold in whether the game is over or not
  if(hist.isGameFinished)
    hash ^= Board::ZOBRIST_GAME_IS_OVER;

  return hash;
}

Hash128 GraphHash::getGraphHash(const BoardHistory& hist, Player nextPlayer) {
  return getStateHash(hist, nextPlayer);
}
