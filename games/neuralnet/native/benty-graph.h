#ifndef BENTY_GRAPH_H
#define BENTY_GRAPH_H

#include "../../game/bentygraph.h"

#include <algorithm>
#include <array>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace BentYGraph {

struct Geometry {
  int tensorLen;
  std::vector<int> points;
  std::vector<std::array<float,10>> features;
  // One feature index per query/key pair, in query-major order.
  std::vector<size_t> featureIndices;
};

inline Geometry buildGeometry(int tensorLen) {
  BentY::Graph graph(tensorLen);
  Geometry geometry;
  geometry.tensorLen = tensorLen;
  geometry.points = std::move(graph.points);
  const int count = static_cast<int>(geometry.points.size());
  std::array<int,3> corners;
  for(int i = 0; i < 3; i++)
    corners[i] = static_cast<int>(std::lower_bound(geometry.points.begin(),geometry.points.end(),graph.corners[i]) - geometry.points.begin());
  std::vector<int> distances;
  distances.reserve(count*count);
  for(int start : geometry.points) {
    auto row = graph.distancesFrom(start);
    for(int pos : geometry.points)
      distances.push_back(row[pos]);
  }
  const float scale = static_cast<float>(distances[corners[0]*count+corners[1]]);
  std::map<std::array<float,10>,size_t> featureIndex;
  geometry.featureIndices.reserve(count*count);
  for(int query = 0; query < count; query++) {
    for(int key = 0; key < count; key++) {
      const int d = distances[query*count+key];
      std::array<std::pair<int,int>,3> pairs;
      for(int corner = 0; corner < 3; corner++)
        pairs[corner] = {distances[corners[corner]*count+query],distances[corners[corner]*count+key]};
      std::sort(pairs.begin(),pairs.end());
      const std::array<float,10> features = {
        1.0f/(1.0f+d), float(d == 0), float(d == 1), float(d == 2),
        pairs[0].first/scale, pairs[0].second/scale,
        pairs[1].first/scale, pairs[1].second/scale,
        pairs[2].first/scale, pairs[2].second/scale
      };
      const auto inserted = featureIndex.emplace(features,geometry.features.size());
      if(inserted.second)
        geometry.features.push_back(features);
      geometry.featureIndices.push_back(inserted.first->second);
    }
  }
  return geometry;
}

inline const Geometry& geometry(int tensorLen) {
  static std::mutex mutex;
  static std::map<int,Geometry> cache;
  std::lock_guard<std::mutex> lock(mutex);
  auto found = cache.find(tensorLen);
  if(found == cache.end())
    found = cache.emplace(tensorLen,buildGeometry(tensorLen)).first;
  return found->second;
}

}

#endif
