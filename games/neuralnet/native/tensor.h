#pragma once

// Tensor-only interface; board rules and symmetries stay in the engine.
namespace NativeTensor {
constexpr int NUM_SPATIAL_FEATURES = 22;
constexpr int NUM_GLOBAL_FEATURES = 19;

enum class Packing { Dense, Y, Yavalath };

// Each output row has one policy logit per cell, followed by these values.
enum ExtraOutputOffset {
  POLICY_PASS = 0,
  WIN = 1,
  LOSS = 2,
  NO_RESULT = 3,
  VAR_TIME_LEFT = 4,
  SHORTTERM_WINLOSS_ERROR = 5,
  NUM_EXTRA_OUTPUTS = 6,
};
}
