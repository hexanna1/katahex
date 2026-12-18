#include "../game/gamelogic.h"
#include "../game/benty.h"
#include "../game/ypruning.h"

/*
 * gamelogic.cpp
 * Logics of game rules
 * Some other game logics are in board.h/cpp
 *
 */

#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <vector>

using namespace std;

static int8_t getColor(const int8_t* buf, int xs, int ys, int x, int y) {
  if(x < 0 || x >= xs || y < 0 || y >= ys)
    return 2;
  return buf[x + y * xs];
}

static bool checkConnectionHelper(int8_t* buf, int xs, int ys, int x0, int y0, bool includeJumpConnection) {
  // 0 empty, 1 pla, 2 opp or marked as jump gap or outside board, 3 top connection, 4 bottom connection
  buf[x0 + y0 * xs] = 3;
  //connect locations
  const int dxs[7] = {0, 1, 1, 0, -1, -1, 0};
  const int dys[7] = {-1, -1, 0, 1, 1, 0, -1};
  for (int d = 0; d < 6; d++)
  {
    int x = x0 + dxs[d];
    int y = y0 + dys[d];
    int c = getColor(buf, xs, ys, x, y);
    if(c == 4)
      return true;
    else if(c == 1) {
      bool res = checkConnectionHelper(buf, xs, ys, x, y, includeJumpConnection);
      if(res)
        return true;
    }
  }
  if(includeJumpConnection) {
    // jump locations
    const int dxs2[6] = {1, 2, 1, -1, -2, -1};
    const int dys2[6] = {-2, -1, 1, 2, 1, -1};
    for(int d = 0; d < 6; d++) {
      int x = x0 + dxs2[d];
      int y = y0 + dys2[d];
      int c = getColor(buf, xs, ys, x, y);
      if(c == 4) {
        if(
          getColor(buf, xs, ys, x0 + dxs[d], y0 + dys[d]) == 0 &&
          getColor(buf, xs, ys, x0 + dxs[d + 1], y0 + dys[d + 1]) == 0)
          return true;
      } else if(c == 1) {
        if(
          getColor(buf, xs, ys, x0 + dxs[d], y0 + dys[d]) == 0 &&
          getColor(buf, xs, ys, x0 + dxs[d + 1], y0 + dys[d + 1]) == 0) {
          buf[x0 + dxs[d] + xs * (y0 + dys[d])] = 2;
          buf[x0 + dxs[d + 1] + xs * (y0 + dys[d + 1])] = 2;
          bool res = checkConnectionHelper(buf, xs, ys, x, y, includeJumpConnection);
          if(res)
            return true;
        }
      }
    }
  }
  return false;

}
bool Board::checkHexConnection(int8_t* buf, Player pla, bool includeJumpConnection) const {
  int xs = x_size, ys = y_size;
  if(xs == 0 || ys == 0)
    return false;
  Player opp = getOpp(pla);
  // firstly, copy the board
  //0 empty, 1 pla, 2 opp or marked as jump gap, 3 top connection, 4 bottom connection
  //always connect at y axis. if white, transpose

  if(pla == C_BLACK) {
    for(int y = 0; y < ys; y++)
      for(int x = 0; x < xs; x++) {
        Loc loc = Location::getLoc(x, y, xs);
        Color c = colors[loc];
        buf[x + y * xs] = c == pla ? 1 : c == opp ? 2 : 0;
      }
  }
  else {
    std::swap(xs, ys);
    for(int y = 0; y < ys; y++)
      for(int x = 0; x < xs; x++) {
        Loc loc = Location::getLoc(y, x, ys);
        Color c = colors[loc];
        buf[x + y * xs] = c == pla ? 1 : c == opp ? 2 : 0;
      }
  }
  //mark top connection and bottom connection
  // bottom 1st row
  for(int x = 0; x < xs; x++) {
    if(buf[(ys - 1) * xs + x] == 1)
      buf[(ys - 1) * xs + x] = 4;
  }
  if(includeJumpConnection && ys >= 2) {
    // bottom 2nd row, considering jump connection
    for(int x = 1; x < xs; x++) {
      if(buf[(ys - 2) * xs + x] == 1 && buf[(ys - 1) * xs + x] == 0 && buf[(ys - 1) * xs + x - 1] == 0)
        buf[(ys - 2) * xs + x] = 4;
    }
  }

  //search from top
  bool connected = false;
  // top 1st row
  for(int x = 0; x < xs; x++) {
    if(connected)
      break;
    if(buf[x] == 4)
      return true;
    if(buf[x] == 1)
      connected |= checkConnectionHelper(buf, xs, ys, x, 0, includeJumpConnection);
  }
  if(includeJumpConnection && ys >= 2) {
    // top 2nd row, considering jump connection
    for(int x = 0; x < xs - 1; x++) {
      if(connected)
        break;
      if(buf[x] == 0 && buf[x + 1] == 0) {
        if(buf[xs + x] == 4)
          return true;
        if(buf[xs + x] == 1)
          connected |= checkConnectionHelper(buf, xs, ys, x, 1, includeJumpConnection);
      }
    }
  }


  return connected;
}


bool Board::isHexDeadOrCaptured(Loc loc) const {
  assert(IS_CAPTURETABLE_INITALIZED);
  if(!isOnBoard(loc))
    return true;
  if(colors[loc] != C_EMPTY)
    return true;
  // connect locations
  const int dxs[6] = {0, 1, 1, 0, -1, -1};
  const int dys[6] = {-1, -1, 0, 1, 1, 0};

  int x0 = Location::getX(loc, x_size);
  int y0 = Location::getY(loc, x_size);

  int surroundings = 0;
  for (int d = 0; d < 6; d++) {
    int x = x0 + dxs[d];
    int y = y0 + dys[d];
    Color c = C_WALL;
    if(x >= 0 && x < x_size && y >= 0 && y < y_size)
      c = colors[Location::getLoc(x, y, x_size)];
    else if(x == -1) {
      if(y >= 1 && y < y_size)
        c = C_WHITE;
      else
        c = C_WALL;
    }
    else if(x == x_size) {
      if(y >= 0 && y < y_size - 1)
        c = C_WHITE;
      else
        c = C_WALL;
    }
    else if(y == -1) {
      if(x >= 1 && x < x_size)
        c = C_BLACK;
      else
        c = C_WALL;
    }
    else if(y == y_size) {
      if(x >= 0 && x < x_size - 1)
        c = C_BLACK;
      else
        c = C_WALL;
    }
    else ASSERT_UNREACHABLE;


    surroundings *= 4;
    surroundings += c;
  }

  return CAPTURE_TABLE[surroundings] != 0;

}

static bool checkYVirtualConnection(const Board& board, int8_t* buf, Player pla) {
  const int n = board.x_size;
  const BentY::Topology* graph = board.shape == BoardShape::BentY ? &BentY::getTopology(n) : nullptr;
  std::fill(buf, buf + (n + 1) * (n + 1), 0);
  const int dx[7] = {0, 1, 1, 0, -1, -1, 0};
  const int dy[7] = {-1, -1, 0, 1, 1, 0, -1};
  Loc offsets[7];
  for(int d = 0; d < 7; d++)
    offsets[d] = dx[d] + (n + 1) * dy[d];
  std::vector<Loc> stack;
  stack.reserve(board.playableArea());

  // Each tree has a simultaneous reply strategy: 1 marks its visited stones,
  // 2 reserves empty carriers. A side is a contact label, never a transit node.
  for(int y = 0; y < n; y++) {
    for(int x = 0; x < (graph ? n : n - y); x++) {
      Loc root = Location::getLoc(x, y, n);
      if(board.colors[root] != pla || buf[root] != 0)
        continue;
      int sides = 0;
      stack.clear();
      stack.push_back(root);
      buf[root] = 1;
      while(!stack.empty()) {
        Loc loc = stack.back();
        stack.pop_back();
        const int lx = Location::getX(loc, n);
        const int ly = Location::getY(loc, n);
        const int pos = ly * n + lx;
        sides |= graph ? graph->sideMasks[pos] : board.sideMask(loc);

        auto edgeContact = [&](int side, Loc a, Loc b) {
          if((sides & side) == 0 && board.colors[a] == C_EMPTY && board.colors[b] == C_EMPTY &&
             buf[a] == 0 && buf[b] == 0) {
            buf[a] = buf[b] = 2;
            sides |= side;
          }
        };
        if(graph) {
          for(const auto& contact : graph->sideContacts[pos])
            edgeContact(contact.side,contact.a,contact.b);
        }
        else {
          if(ly == 1)
            edgeContact(1, Location::getLoc(lx, 0, n), Location::getLoc(lx + 1, 0, n));
          if(lx == 1)
            edgeContact(2, Location::getLoc(0, ly, n), Location::getLoc(0, ly + 1, n));
          if(lx + ly == n - 2)
            edgeContact(4, Location::getLoc(lx + 1, ly, n), Location::getLoc(lx, ly + 1, n));
        }
        if(sides == 7)
          return true;

        Loc adjacent[6];
        int numAdjacent = 6;
        if(graph)
          numAdjacent = board.getAdjacentLocs(loc,adjacent);
        else {
          for(int d = 0; d < 6; d++)
            adjacent[d] = loc + offsets[d];
        }
        for(int d = 0; d < numAdjacent; d++) {
          Loc adj = adjacent[d];
          if(board.colors[adj] == pla && buf[adj] == 0) {
            buf[adj] = 1;
            stack.push_back(adj);
          }
        }
        auto bridge = [&](Loc next, Loc a, Loc b) {
          if(board.colors[next] == pla && buf[next] == 0 &&
             board.colors[a] == C_EMPTY && board.colors[b] == C_EMPTY && buf[a] == 0 && buf[b] == 0) {
            buf[a] = buf[b] = 2;
            buf[next] = 1;
            stack.push_back(next);
          }
        };
        if(graph) {
          for(const auto& link : graph->bridges[pos])
            bridge(link.endpoint,link.a,link.b);
        }
        else {
          for(int d = 0; d < 6; d++) {
            int bx = lx + dx[d] + dx[d + 1];
            int by = ly + dy[d] + dy[d + 1];
            if(board.isPlayablePoint(bx, by))
              bridge(Location::getLoc(bx, by, n),loc + offsets[d],loc + offsets[d + 1]);
          }
        }
      }
    }
  }
  return false;
}

bool Board::checkConnection(int8_t* buf, Player pla, bool includeJumpConnection) const {
  if(shape == BoardShape::Hex)
    return checkHexConnection(buf,pla,includeJumpConnection);
  if((shape == BoardShape::Y || shape == BoardShape::BentY) && includeJumpConnection)
    return checkYVirtualConnection(*this, buf, pla);
  std::fill(buf, buf + (x_size + 1) * (y_size + 1), 0);
  std::vector<Loc> stack;
  stack.reserve(playableArea());

  // A winning Y component must touch the top side. Other components cannot win.
  const int startRows = shape == BoardShape::Y ? 1 : y_size;
  for(int y = 0; y < startRows; y++) {
    for(int x = 0; x < x_size; x++) {
      Loc start = Location::getLoc(x, y, x_size);
      if(colors[start] != pla || buf[start] != 0)
        continue;

      int sidesTouched = 0;
      buf[start] = 1;
      stack.clear();
      stack.push_back(start);

      while(!stack.empty()) {
        Loc loc = stack.back();
        stack.pop_back();

        sidesTouched |= sideMask(loc);
        if(sidesTouched == 7)
          return true;

        Loc adjacent[6];
        int numAdjacent = getAdjacentLocs(loc, adjacent);
        for(int adjIdx = 0; adjIdx < numAdjacent; adjIdx++) {
          Loc adj = adjacent[adjIdx];
          if(isOnBoard(adj) && colors[adj] == pla && buf[adj] == 0) {
            buf[adj] = 1;
            stack.push_back(adj);
          }
        }
      }
    }
  }

  return false;
}

void Board::initCaptureTable() {
  //first, dead locations
  //3 basic shapes
  {
    //  x x
    // x . x
    //  # #
    int t[6] = {1, 1, 1, 1, 0, 0};
    // two # loc
    for(int a = 0; a < 3; a++)
      for(int b = 0; b < 3; b++) {
        t[4] = a;
        t[5] = b;
        int id = t[0] + t[1] * 4 + t[2] * 16 + t[3] * 64 + t[4] * 256 + t[5] * 1024;
        CAPTURE_TABLE[id] = 1;
      }
  }
  {
    //  x x
    // x . #
    //  # o
    int t[6] = {1, 1, 1, 0, 2, 0};
    // two # loc
    for(int a = 0; a < 3; a++)
      for(int b = 0; b < 3; b++) {
        t[3] = a;
        t[5] = b;
        int id = t[0] + t[1] * 4 + t[2] * 16 + t[3] * 64 + t[4] * 256 + t[5] * 1024;
        CAPTURE_TABLE[id] = 1;
      }
  }
  {
    //  x #
    // x . o
    //  # o
    int t[6] = {1, 1, 0, 2, 2, 0};
    // two # loc
    for(int a = 0; a < 3; a++)
      for(int b = 0; b < 3; b++) {
        t[2] = a;
        t[5] = b;
        int id = t[0] + t[1] * 4 + t[2] * 16 + t[3] * 64 + t[4] * 256 + t[5] * 1024;
        CAPTURE_TABLE[id] = 1;
      }
  }

  // 6 rotates
  for(int id = 0; id < 4096; id++) {
    if(CAPTURE_TABLE[id] != 1)
      continue;
    int t = id;
    for(int rot = 0; rot < 6; rot++) {
      t = 1024 * (t % 4) + t / 4;
      CAPTURE_TABLE[t] = 1;
    }
  }
  // color inverse
  for(int id = 0; id < 4096; id++) {
    if(CAPTURE_TABLE[id] != 1)
      continue;
    int a = id;

    int t[6];
    for (int i = 0; i < 6; i++)
    {
      int c = a % 4;
      t[i] = c == 1 ? 2 : c == 2 ? 1 : 0;
      a /= 4;
    }
    int id2 = t[0] + t[1] * 4 + t[2] * 16 + t[3] * 64 + t[4] * 256 + t[5] * 1024;
    CAPTURE_TABLE[id2] = 1;
  }

  //next, captured or dominated
  //replace any stone of dead shapes with C_EMPTY

  for(int id = 0; id < 4096; id++) {
    if(CAPTURE_TABLE[id] != 1)
      continue;
    for (int i = 0; i < 6; i++)
    {
      int id2 = id & (~(3 << (2 * i)));//replace each stone with 0
      if(CAPTURE_TABLE[id2] == 0)
        CAPTURE_TABLE[id2] = 2;
    }
  }

  //finally, consider "any" color
  //replace each location with 3

  for(int id = 0; id < 4096; id++) {
    if(CAPTURE_TABLE[id] == 0)
      continue;

    for(int k = 0; k < 64; k++) {
      int m = k;
      int c = 0;
      for (int i = 0; i < 6; i++)
      {
        c *= 4;
        if (m % 2)
        {
          c |= 3;
        }
        m /= 2;
      }
      int id2 = id | c;//replace each loc with 3

      if(CAPTURE_TABLE[id2] == 0)
        CAPTURE_TABLE[id2] = CAPTURE_TABLE[id];
      else if(CAPTURE_TABLE[id2] == 2 && CAPTURE_TABLE[id] == 1)
        CAPTURE_TABLE[id2] = 1;
    }

  }
  IS_CAPTURETABLE_INITALIZED = true;
}

bool Board::isDeadOrCaptured(Loc loc) const {
  if(shape == BoardShape::Hex)
    return isHexDeadOrCaptured(loc);
  assert(IS_CAPTURETABLE_INITALIZED);
  if(!isOnBoard(loc) || colors[loc] != C_EMPTY)
    return true;
  return (shape == BoardShape::Y || shape == BoardShape::BentY) && YPruning::isDeadOrCaptured(*this,loc);
}

Color GameLogic::checkWinnerAfterPlayed(
  const Board& board,
  const BoardHistory& hist,
  Player pla,
  Loc loc,
  int8_t* bufferForCheckingWinner) {
  if(board.shape == BoardShape::Hex) {
    if(board.checkConnection(bufferForCheckingWinner,pla,hist.rules.maxMoves == 0))
      return pla;
    if(loc == Board::PASS_LOC)
      return hist.passIsLoss ? getOpp(pla) : C_WALL;
  }
  else if(loc == Board::PASS_LOC)
    return getOpp(pla);

  if(board.shape == BoardShape::Yavalath) {
    bool madeThree = false;
    const int directions[] = {1, board.x_size + 1, board.x_size};
    for(int direction : directions) {
      int length = 1;
      for(int sign : {-1, 1}) {
        for(Loc next = loc + sign * direction; board.isOnBoard(next) && board.colors[next] == pla; next += sign * direction)
          length++;
      }
      // A four takes precedence even if the move also makes a three on another axis.
      if(length >= 4)
        return pla;
      if(length == 3)
        madeThree = true;
    }
    if(madeThree)
      return getOpp(pla);
    if(board.numStonesOnBoard() == board.playableArea())
      return C_EMPTY;
  }
  else if(board.shape != BoardShape::Hex &&
          board.checkConnection(bufferForCheckingWinner, pla, hist.rules.maxMoves == 0))
    return pla;

  //check maxmoves
  if (hist.rules.maxMoves > 0)
  {
    int currentMovenum = board.numStonesOnBoard();
    if(currentMovenum >= hist.rules.maxMoves)
      return C_EMPTY;
  }


  return C_WALL;
}

GameLogic::ResultsBeforeNN::ResultsBeforeNN() {
  inited = false;
  winner = C_WALL;
  myOnlyLoc = Board::NULL_LOC;
}

void GameLogic::ResultsBeforeNN::init(const Board& board, const BoardHistory& hist, Color nextPlayer) {
  (void)board;
  (void)hist;
  (void)nextPlayer;
  if(inited)
    return;
  inited = true;

  return;
}
