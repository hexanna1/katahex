#include "../game/boardhistory.h"

using namespace std;

BoardHistory::BoardHistory(const Board& board, Player pla, const Rules&)
  :initialBoard(board), initialPla(pla), presumedNextMovePla(pla)
{}

void BoardHistory::clear(const Board& board, Player pla, const Rules&) {
  moveHistory.clear();

  initialBoard = board;
  initialPla = pla;
  initialTurnNumber = 0;

  presumedNextMovePla = pla;

  isGameFinished = false;
  winner = C_EMPTY;
  isResignation = false;
}

void BoardHistory::setInitialTurnNumber(int64_t n) {
  initialTurnNumber = n;
}

void BoardHistory::setPassIsLoss(bool b) {
  passIsLoss = b;
}

void BoardHistory::printBasicInfo(ostream& out, const Board& board) const {
  Board::printBoard(out, board, Board::NULL_LOC, &moveHistory);
  out << "Next player: " << PlayerIO::playerToString(presumedNextMovePla) << endl;
  out << "Rules: " << rules.toJsonString() << endl;
}

void BoardHistory::printDebugInfo(ostream& out, const Board& board) const {
  out << board << endl;
  out << "Initial pla " << PlayerIO::playerToString(initialPla) << endl;
  out << "Rules " << rules << endl;
  out << "Presumed next pla " << PlayerIO::playerToString(presumedNextMovePla) << endl;
  out << "Game result " << isGameFinished << " " << PlayerIO::playerToString(winner) << " "
      << isNoResult << " " << isResignation << endl;
  out << "Last moves ";
  for(int i = 0; i<moveHistory.size(); i++)
    out << Location::toString(moveHistory[i].loc,board) << " ";
  out << endl;
}

void BoardHistory::setWinnerByResignation(Player pla) {
  isGameFinished = true;
  isResignation = true;
  winner = pla;
}

void BoardHistory::setWinner(Player pla) {
  isGameFinished = true;
  isResignation = false;
  winner = pla;
}

bool BoardHistory::makeBoardMoveTolerant(Board& board, Loc moveLoc, Player movePla) {
  if(!isLegal(board,moveLoc,movePla))
    return false;
  makeBoardMoveAssumeLegal(board,moveLoc,movePla);
  return true;
}

void BoardHistory::makeBoardMoveAssumeLegal(Board& board, Loc moveLoc, Player movePla) {

  //If somehow we're making a move after the game was ended, just clear those values and continue
  isGameFinished = false;
  winner = C_EMPTY;
  isResignation = false;

  board.playMoveAssumeLegal(moveLoc,movePla);

  moveHistory.push_back(Move(moveLoc,movePla));
  presumedNextMovePla = getOpp(movePla);

  Color result = checkWinnerAfterPlayed(board,movePla,moveLoc);
  if(result != C_WALL)
    setWinner(result);
}

Hash128 BoardHistory::getGraphHash(const Board& board, Player nextPlayer) const {
  Hash128 hash = board.getSitHash(nextPlayer);

  hash ^= Rules::ZOBRIST_SCORING_RULE_HASH;
  if(!moveHistory.empty())
    hash ^= Board::ZOBRIST_LASTMOVE_HASH[moveHistory.back().loc];
  if(isGameFinished)
    hash ^= Board::ZOBRIST_GAME_IS_OVER;
  return hash;
}
