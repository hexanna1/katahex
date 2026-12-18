#ifndef GAME_BOARDHISTORY_H_
#define GAME_BOARDHISTORY_H_

#include "../core/global.h"
#include "../core/hash.h"
#include "../game/board.h"
#include "../game/rules.h"

struct BoardHistory {
  static constexpr Rules rules{};
  std::vector<Move> moveHistory;

  // The position and turn number before the first move in moveHistory.
  Board initialBoard;
  Player initialPla = P_BLACK;
  int64_t initialTurnNumber = 0;
  int64_t getCurrentTurnNumber() const { return std::max((int64_t)0,initialTurnNumber + (int64_t)moveHistory.size()); }

  Player presumedNextMovePla = P_BLACK;
  bool passIsLoss = true;
  bool isGameFinished = false;
  Player winner = C_EMPTY;
  static constexpr bool isNoResult = false; // Draws have an empty winner and are recorded as 0 in SGF.
  bool isResignation = false;

  BoardHistory() = default;
  BoardHistory(const Board& board, Player pla, const Rules& rules);

  void clear(const Board& board, Player pla, const Rules& rules);
  void setInitialTurnNumber(int64_t n);
  void setPassIsLoss(bool b);

  bool isLegal(const Board& board, Loc moveLoc, Player movePla) const { return board.isLegal(moveLoc,movePla); }
  void makeBoardMoveAssumeLegal(Board& board, Loc moveLoc, Player movePla);
  bool makeBoardMoveTolerant(Board& board, Loc moveLoc, Player movePla);

  void setWinnerByResignation(Player pla);
  void setWinner(Color pla);

  void printBasicInfo(std::ostream& out, const Board& board) const;
  void printDebugInfo(std::ostream& out, const Board& board) const;

  Hash128 getGraphHash(const Board& board, Player nextPlayer) const;

private:
  // C_EMPTY for a draw, C_WALL while play continues.
  Color checkWinnerAfterPlayed(const Board& board, Player pla, Loc loc) const;
};

#endif  // GAME_BOARDHISTORY_H_
