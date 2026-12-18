#ifndef GAME_BENTY_H_
#define GAME_BENTY_H_

#include <array>
#include <vector>

namespace BentY {

// Endpoints and carriers are Board locations.
struct Bridge {
  int endpoint;
  int a, b;
};

struct SideContact {
  int side;
  int a, b;
};

struct Topology {
  std::vector<bool> playable;
  std::vector<int> sideMasks;
  std::vector<std::vector<int>> neighbors;
  // Board locations in neighbor-path/cycle order; unused slots are NULL_LOC.
  std::vector<std::array<int,6>> captureLocs;
  std::vector<std::vector<Bridge>> bridges;
  std::vector<std::vector<SideContact>> sideContacts;
  std::vector<std::array<int,6>> symPos;

  explicit Topology(int tensorLen);
};

bool isSupportedTensorLen(int tensorLen);
const Topology& getTopology(int tensorLen);

}

#endif
