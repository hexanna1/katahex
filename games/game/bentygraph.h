#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <numeric>
#include <queue>
#include <vector>

namespace BentY {

// Tensor positions are shared by the rules and inference. Board locations
// and packed attention indices are derived separately from these positions.
struct Graph {
  std::vector<int> points;
  std::vector<bool> playable;
  std::vector<int> sideMasks;
  std::vector<std::vector<int>> neighbors;
  std::array<int,3> corners;

  explicit Graph(int len)
    : playable(len*len,false), sideMasks(len*len,0), neighbors(len*len), corners{-1,-1,-1} {
    const int n = 2*(len-1)/3;
    const int k = n/2;

    // Lay out three overlapping triangles and identify the pairs of
    // positions along the three seams. Each pair keeps its first position.
    auto pos = [=](int copy, int row, int col) {
      return (row + (copy == 0 ? k : 0))*len + col + (copy == 1 ? 0 : k);
    };
    std::vector<int> vertex(len*len);
    std::iota(vertex.begin(),vertex.end(),0);
    for(int row = 0; row < k; row++)
      vertex[pos(2,row,0)] = pos(1,row,row);
    for(int row = k+1; row <= n; row++) {
      vertex[pos(2,n,row)] = pos(0,row,row);
      vertex[pos(1,n,n-row)] = pos(0,row,0);
    }

    auto connect = [&](int a, int b) {
      if(a != b) {
        neighbors[a].push_back(b);
        neighbors[b].push_back(a);
      }
    };
    for(int copy = 0; copy < 3; copy++) {
      for(int row = 0; row <= n; row++) {
        for(int col = 0; col <= row; col++) {
          int a = vertex[pos(copy,row,col)];
          playable[a] = true;
          if(col < row)
            connect(a,vertex[pos(copy,row,col+1)]);
          if(row < n) {
            connect(a,vertex[pos(copy,row+1,col)]);
            connect(a,vertex[pos(copy,row+1,col+1)]);
          }
        }
      }
    }

    for(int row = 0; row < n; row++)
      sideMasks[vertex[pos(1,row,0)]] |= 1;
    sideMasks[vertex[pos(0,n,0)]] |= 1;
    for(int col = 0; col <= n; col++)
      sideMasks[vertex[pos(0,n,col)]] |= 2;
    sideMasks[vertex[pos(0,n,n)]] |= 4;
    for(int row = 1; row < n; row++)
      sideMasks[vertex[pos(2,row,row)]] |= 4;
    sideMasks[vertex[pos(1,0,0)]] |= 4;

    constexpr int cornerMasks[] = {5,3,6};
    for(int p = 0; p < len*len; p++) {
      if(!playable[p])
        continue;
      points.push_back(p);
      auto& near = neighbors[p];
      std::sort(near.begin(),near.end());
      near.erase(std::unique(near.begin(),near.end()),near.end());
      assert(near.size() >= 3 && near.size() <= 6);
      for(int i = 0; i < 3; i++) {
        if(sideMasks[p] == cornerMasks[i]) {
          assert(corners[i] < 0);
          corners[i] = p;
        }
      }
    }
    assert(corners[0] >= 0 && corners[1] >= 0 && corners[2] >= 0);
  }

  std::vector<int> distancesFrom(int start) const {
    std::vector<int> distances(neighbors.size(),-1);
    std::queue<int> pending;
    distances[start] = 0;
    pending.push(start);
    while(!pending.empty()) {
      int current = pending.front();
      pending.pop();
      for(int next: neighbors[current]) {
        if(distances[next] < 0) {
          distances[next] = distances[current]+1;
          pending.push(next);
        }
      }
    }
    return distances;
  }
};

}
