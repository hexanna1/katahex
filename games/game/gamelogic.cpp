#include "../game/boardhistory.h"
#include "../game/benty.h"
#include "../game/ypruning.h"

#include <algorithm>
#include <cassert>
#include <array>
#include <vector>

using namespace std;

// Clockwise, repeating the first direction for bridges across adjacent pairs.
static constexpr int dx[] = {0, 1, 1, 0, -1, -1, 0};
static constexpr int dy[] = {-1, -1, 0, 1, 1, 0, -1};

static int8_t getColor(const int8_t* buf, int xs, int ys, int x, int y) {
  if(x < 0 || x >= xs || y < 0 || y >= ys)
    return 2;
  return buf[x + y * xs];
}

static bool checkConnectionHelper(int8_t* buf, int xs, int ys, int x0, int y0) {
  // 0 empty, 1 pla, 2 opp or marked as jump gap or outside board, 3 top connection, 4 bottom connection
  buf[x0 + y0 * xs] = 3;
  //connect locations
  for (int d = 0; d < 6; d++)
  {
    int x = x0 + dx[d];
    int y = y0 + dy[d];
    int c = getColor(buf, xs, ys, x, y);
    if(c == 4)
      return true;
    else if(c == 1) {
      bool res = checkConnectionHelper(buf, xs, ys, x, y);
      if(res)
        return true;
    }
  }
  // A bridge needs two empty cells that have not been used by another bridge.
  for(int d = 0; d < 6; d++) {
    int x = x0 + dx[d] + dx[d+1];
    int y = y0 + dy[d] + dy[d+1];
    int c = getColor(buf,xs,ys,x,y);
    if(c != 1 && c != 4)
      continue;
    if(getColor(buf,xs,ys,x0+dx[d],y0+dy[d]) != 0 ||
       getColor(buf,xs,ys,x0+dx[d+1],y0+dy[d+1]) != 0)
      continue;
    if(c == 4)
      return true;
    buf[x0 + dx[d] + xs * (y0 + dy[d])] = 2;
    buf[x0 + dx[d+1] + xs * (y0 + dy[d+1])] = 2;
    if(checkConnectionHelper(buf,xs,ys,x,y))
      return true;
  }
  return false;
}

bool Board::checkHexConnection(int8_t* buf, Player pla) const {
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
  if(ys >= 2) {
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
      connected |= checkConnectionHelper(buf, xs, ys, x, 0);
  }
  if(ys >= 2) {
    // top 2nd row, considering jump connection
    for(int x = 0; x < xs - 1; x++) {
      if(connected)
        break;
      if(buf[x] == 0 && buf[x + 1] == 0) {
        if(buf[xs + x] == 4)
          return true;
        if(buf[xs + x] == 1)
          connected |= checkConnectionHelper(buf, xs, ys, x, 1);
      }
    }
  }


  return connected;
}


// A dead pattern with one required stone missing is also an inferior move.
// X and O are opposite colors, dots are unconstrained. A corner wall can
// stand for either color, without using the one missing stone.
static bool matchesHexPattern(int pattern, const char* shape, Color xColor, int rotation) {
  bool missing = false;
  for(int i = 0; i < 6; i++) {
    if(shape[i] == '.')
      continue;
    Color actual = (pattern >> (2*((i+rotation)%6))) & 3;
    Color required = shape[i] == 'X' ? xColor : getOpp(xColor);
    if(actual == required || actual == C_WALL)
      continue;
    if(missing || actual != C_EMPTY)
      return false;
    missing = true;
  }
  return true;
}

static const array<bool,4096>& hexCaptureTable() {
  static const auto table = [] {
    array<bool,4096> result{};
    for(const char* shape : {"XXXX..", "XXX.O.", "XX.OO."})
      for(Color xColor : {C_BLACK, C_WHITE})
        for(int rotation = 0; rotation < 6; rotation++)
          for(int p = 0; p < 4096; p++)
            result[p] = result[p] || matchesHexPattern(p,shape,xColor,rotation);
    return result;
  }();
  return table;
}

bool Board::isHexDeadOrCaptured(Loc loc) const {
  if(!isOnBoard(loc))
    return true;
  if(colors[loc] != C_EMPTY)
    return true;

  int x0 = Location::getX(loc, x_size);
  int y0 = Location::getY(loc, x_size);

  int surroundings = 0;
  for (int d = 0; d < 6; d++) {
    int x = x0 + dx[d];
    int y = y0 + dy[d];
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

  return hexCaptureTable()[surroundings];
}

static bool checkYVirtualConnection(const Board& board, int8_t* buf, Player pla) {
  const int n = board.x_size;
  const BentY::Topology* graph = board.shape == BoardShape::BentY ? &BentY::getTopology(n) : nullptr;
  std::fill(buf, buf + (n + 1) * (n + 1), 0);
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

bool Board::checkConnection(Player pla) const {
  int8_t buf[MAX_ARR_SIZE];
  if(shape == BoardShape::Hex)
    return checkHexConnection(buf,pla);
  if(shape == BoardShape::Y || shape == BoardShape::BentY)
    return checkYVirtualConnection(*this,buf,pla);
  return false;
}

bool Board::isDeadOrCaptured(Loc loc) const {
  if(shape == BoardShape::Hex)
    return isHexDeadOrCaptured(loc);
  if(!isOnBoard(loc) || colors[loc] != C_EMPTY)
    return true;
  return (shape == BoardShape::Y || shape == BoardShape::BentY) && YPruning::isDeadOrCaptured(*this,loc);
}

Color BoardHistory::checkWinnerAfterPlayed(const Board& board, Player pla, Loc loc) const {
  if(board.shape == BoardShape::Hex && board.checkConnection(pla))
    return pla;
  if(loc == Board::PASS_LOC)
    return board.shape == BoardShape::Hex && !passIsLoss ? C_WALL : getOpp(pla);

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
  else if(board.shape != BoardShape::Hex && board.checkConnection(pla))
    return pla;
  return C_WALL;
}
