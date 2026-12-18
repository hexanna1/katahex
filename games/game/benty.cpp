#include "benty.h"
#include "board.h"

#include <algorithm>
#include <cassert>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

using namespace std;

namespace BentY {

bool isSupportedTensorLen(int tensorLen) {
  return tensorLen >= 7 && tensorLen <= Board::MAX_LEN && (tensorLen - 1) % 6 == 0;
}

static int checkedLength(int tensorLen) {
  if(!isSupportedTensorLen(tensorLen))
    throw invalid_argument("Unsupported Bent-Y tensor length");
  return tensorLen;
}

Topology::Topology(int tensorLen)
  : Graph(checkedLength(tensorLen)),
    captureLocs(tensorLen * tensorLen),
    bridges(tensorLen * tensorLen),
    sideContacts(tensorLen * tensorLen),
    symPos(tensorLen * tensorLen) {
  auto boardLoc = [tensorLen](int pos) {
    return Location::getLoc(pos % tensorLen,pos / tensorLen,tensorLen);
  };
  // Two common empty neighbors form a bridge; goal sides are terminal contacts.
  for(int pos : points) {
    const auto& near = neighbors[pos];
    set<int> candidates;
    for(int adjacent : near)
      candidates.insert(neighbors[adjacent].begin(),neighbors[adjacent].end());
    for(int next : candidates) {
      if(next == pos || binary_search(near.begin(),near.end(),next))
        continue;
      vector<int> common;
      for(int adjacent : near) {
        if(binary_search(neighbors[next].begin(),neighbors[next].end(),adjacent))
          common.push_back(adjacent);
      }
      for(int i = 0; i < (int)common.size(); i++) {
        for(int j = i + 1; j < (int)common.size(); j++)
          bridges[pos].push_back({boardLoc(next),boardLoc(common[i]),boardLoc(common[j])});
      }
    }
    for(int side : {1,2,4}) {
      if(sideMasks[pos] & side)
        continue;
      vector<int> contacts;
      for(int adjacent : near) {
        if(sideMasks[adjacent] & side)
          contacts.push_back(adjacent);
      }
      for(int i = 0; i < (int)contacts.size(); i++) {
        for(int j = i + 1; j < (int)contacts.size(); j++)
          sideContacts[pos].push_back({side,boardLoc(contacts[i]),boardLoc(contacts[j])});
      }
    }
  }

  // Recover each vertex's neighbor path/cycle from graph edges, including seams.
  for(int pos : points) {
    auto& ordered = captureLocs[pos];
    ordered.fill(Board::NULL_LOC);
    const auto& near = neighbors[pos];
    int start = near.front();
    for(int next : near) {
      int degree = 0;
      for(int adjacent : neighbors[next])
        degree += binary_search(near.begin(),near.end(),adjacent);
      if(degree == 1) {
        start = next;
        break;
      }
    }
    int previous = -1, current = start;
    for(int i = 0; i < (int)near.size(); i++) {
      ordered[i] = boardLoc(current);
      int next = -1;
      for(int adjacent : neighbors[current]) {
        if(adjacent != previous && binary_search(near.begin(),near.end(),adjacent)) {
          next = adjacent;
          break;
        }
      }
      previous = current;
      current = next;
    }
  }

  vector<array<int,3>> cornerDistances(tensorLen * tensorLen);
  for(int corner = 0; corner < 3; corner++) {
    auto distances = distancesFrom(corners[corner]);
    for(int pos : points)
      cornerDistances[pos][corner] = distances[pos];
  }
  for(int pos = 0; pos < tensorLen * tensorLen; pos++)
    symPos[pos].fill(pos);

  map<array<int,3>,int> posByCornerDistances;
  for(int pos : points) {
    assert(cornerDistances[pos][0] >= 0 && cornerDistances[pos][1] >= 0 && cornerDistances[pos][2] >= 0);
    posByCornerDistances.emplace(cornerDistances[pos],pos);
  }
  assert(posByCornerDistances.size() == points.size());

  static const int cornerPermutations[6][3] = {
    {0,1,2}, {1,2,0}, {2,0,1}, {0,2,1}, {1,0,2}, {2,1,0},
  };
  for(int pos : points) {
    for(int symmetry = 0; symmetry < 6; symmetry++) {
      array<int,3> transformedDistances;
      for(int corner = 0; corner < 3; corner++)
        transformedDistances[cornerPermutations[symmetry][corner]] = cornerDistances[pos][corner];
      auto match = posByCornerDistances.find(transformedDistances);
      assert(match != posByCornerDistances.end());
      symPos[pos][symmetry] = match->second;
    }
  }

#ifndef NDEBUG
  int m = (tensorLen - 1) / 6;
  assert(points.size() == (size_t)(20 * m * m + 6 * m + 1));
  assert(count_if(neighbors.begin(),neighbors.end(),[](const auto& near) { return near.size() == 5; }) == 3);
  set<pair<int,int>> edges;
  for(int pos : points)
    for(int next : neighbors[pos])
      edges.insert(minmax(pos,next));
  assert(edges.size() == (size_t)(60 * m * m + 6 * m));
  for(int symmetry = 0; symmetry < 6; symmetry++) {
    set<pair<int,int>> transformedEdges;
    for(const auto& edge: edges)
      transformedEdges.insert(minmax(symPos[edge.first][symmetry], symPos[edge.second][symmetry]));
    assert(transformedEdges == edges);
  }
#endif
}

const Topology& getTopology(int tensorLen) {
  if(!isSupportedTensorLen(tensorLen))
    throw invalid_argument("Unsupported Bent-Y tensor length");
  static const vector<Topology> topologies = []() {
    vector<Topology> result;
    for(int len = 7; len <= Board::MAX_LEN; len += 6)
      result.emplace_back(len);
    return result;
  }();
  return topologies[(tensorLen - 7) / 6];
}

}
