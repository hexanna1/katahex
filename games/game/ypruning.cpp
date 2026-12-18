#include "../game/ypruning.h"
#include "../game/benty.h"

#include <array>
#include <cstdint>

namespace {

constexpr int DX[6] = {0, 1, 1, 0, -1, -1};
constexpr int DY[6] = {-1, -1, 0, 1, 1, 0};
constexpr uint8_t DEAD = 1;

struct Neighborhood {
  unsigned sides;
  std::array<unsigned,6> adjacent;
  std::array<unsigned,6> sideContacts;
};

bool getNeighborhood(unsigned present, Neighborhood& neighborhood) {
  neighborhood = {0, {}, {}};
  // Y-family links are interior cycles of length 5/6, side paths of length 4,
  // or corner paths of length 2/3. Bent-Y supplies its actual graph order.
  for(int count : {6, 5, 4, 3, 2}) {
    for(int start = 0; start < 6; start++) {
      unsigned path = 0;
      for(int i = 0; i < count; i++)
        path |= 1U << ((start + i) % 6);
      if(path != present)
        continue;
      int end = (start + count - 1) % 6;
      for(int i = 0; i < count - 1; i++) {
        int a = (start + i) % 6, b = (start + i + 1) % 6;
        neighborhood.adjacent[a] |= 1U << b;
        neighborhood.adjacent[b] |= 1U << a;
      }
      if(count >= 5) {
        neighborhood.adjacent[start] |= 1U << end;
        neighborhood.adjacent[end] |= 1U << start;
        return true;
      }
      neighborhood.sides = count == 4 ? 1 : 3;
      neighborhood.sideContacts[start] = 1;
      neighborhood.sideContacts[end] = count == 4 ? 1 : 2;
      return true;
    }
  }
  return false;
}

bool preservesConnections(unsigned colored, const Neighborhood& neighborhood) {
  if(colored == 0)
    return true;

  unsigned connected = colored & (~colored + 1);
  while(true) {
    unsigned expanded = connected;
    for(int d = 0; d < 6; d++) {
      if(connected & (1U << d))
        expanded |= neighborhood.adjacent[d] & colored;
    }
    if(expanded == connected)
      break;
    connected = expanded;
  }
  if(connected != colored)
    return false;

  unsigned sides = 0;
  for(int d = 0; d < 6; d++) {
    if(colored & (1U << d))
      sides |= neighborhood.sideContacts[d];
  }
  return (sides & neighborhood.sides) == neighborhood.sides;
}

bool isDeadPattern(int pattern) {
  unsigned present = 0, black = 0, white = 0, empty = 0;
  for(int d = 0; d < 6; d++) {
    int color = (pattern >> (2 * d)) & 3;
    if(color == C_WALL)
      continue;
    present |= 1U << d;
    if(color == C_BLACK)
      black |= 1U << d;
    else if(color == C_WHITE)
      white |= 1U << d;
    else
      empty |= 1U << d;
  }
  Neighborhood neighborhood;
  if(!getNeighborhood(present, neighborhood))
    return false;

  // Quantify over every completion of real empty neighbors. In either color,
  // adding the center must merge no components and add no side contact.
  unsigned blackCompletion = empty;
  while(true) {
    if(!preservesConnections(black | blackCompletion, neighborhood) ||
       !preservesConnections(white | (empty & ~blackCompletion), neighborhood))
      return false;
    if(blackCompletion == 0)
      break;
    blackCompletion = (blackCompletion - 1) & empty;
  }
  return true;
}

const std::array<uint8_t,4096>& captureTable() {
  static const std::array<uint8_t,4096> table = [] {
    std::array<uint8_t,4096> result{};
    for(int pattern = 0; pattern < 4096; pattern++) {
      if(isDeadPattern(pattern))
        result[pattern] = DEAD;
    }
    for(int pattern = 0; pattern < 4096; pattern++) {
      if(result[pattern] == DEAD)
        continue;
      for(int d = 0; d < 6; d++) {
        if(((pattern >> (2 * d)) & 3) != C_EMPTY)
          continue;
        for(int color : {C_BLACK, C_WHITE}) {
          int filled = pattern | (color << (2 * d));
          // Removing one real stone from a dead pattern gives an inferior move.
          // These dead-cell killing certificates support simultaneous pruning.
          if(result[filled] == DEAD)
            result[pattern] = 2;
        }
      }
    }
    return result;
  }();
  return table;
}

}

bool YPruning::isDeadOrCaptured(const Board& board, Loc loc) {
  const int x = Location::getX(loc,board.x_size);
  const int y = Location::getY(loc,board.x_size);
  int pattern = 0;
  if(board.shape == BoardShape::BentY) {
    const auto& adjacent = BentY::getTopology(board.x_size).captureLocs[y * board.x_size + x];
    for(int d = 0; d < 6; d++)
      pattern |= board.colors[adjacent[d]] << (2 * d);
    return captureTable()[pattern] != 0;
  }
  for(int d = 0; d < 6; d++) {
    int nx = x + DX[d], ny = y + DY[d];
    Color color = board.isPlayablePoint(nx,ny)
      ? board.colors[Location::getLoc(nx,ny,board.x_size)] : C_WALL;
    pattern |= color << (2 * d);
  }
  return captureTable()[pattern] != 0;
}
