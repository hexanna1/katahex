#ifndef NEURALNET_NNPOS_H_
#define NEURALNET_NNPOS_H_

#include "../game/board.h"

namespace NNPos {
  constexpr int MAX_BOARD_LEN = Board::MAX_LEN;
  constexpr int MAX_BOARD_AREA = MAX_BOARD_LEN * MAX_BOARD_LEN;
  //Policy output adds +1 for the pass move
  constexpr int MAX_NN_POLICY_SIZE = MAX_BOARD_AREA + 1;
  //Extra score distribution radius, used for writing score in data rows and for the neural net score belief output
  constexpr int EXTRA_SCORE_DISTR_RADIUS = 60;
  //Used various places we clip komi beyond board area.
  constexpr float KOMI_CLIP_RADIUS = 20.0f;

  inline int xyToPos(int x, int y, int nnXLen) { return y * nnXLen + x; }
  inline int locToPos(Loc loc, int boardXSize, int nnXLen, int nnYLen) {
    if(loc == Board::PASS_LOC)
      return nnXLen * nnYLen;
    else if(loc == Board::NULL_LOC)
      return nnXLen * (nnYLen + 1);
    return Location::getY(loc,boardXSize) * nnXLen + Location::getX(loc,boardXSize);
  }
  inline Loc posToLoc(int pos, int boardXSize, int boardYSize, int nnXLen, int nnYLen) {
    if(pos == nnXLen * nnYLen)
      return Board::PASS_LOC;
    int x = pos % nnXLen;
    int y = pos / nnXLen;
    if(x < 0 || x >= boardXSize || y < 0 || y >= boardYSize)
      return Board::NULL_LOC;
    return Location::getLoc(x,y,boardXSize);
  }
  inline int getPassPos(int nnXLen, int nnYLen) { return nnXLen * nnYLen; }
  inline bool isPassPos(int pos, int nnXLen, int nnYLen) { return pos == nnXLen * nnYLen; }
  inline int getPolicySize(int nnXLen, int nnYLen) { return nnXLen * nnYLen + 1; }
}

#endif
