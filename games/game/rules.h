#ifndef GAME_RULES_H_
#define GAME_RULES_H_

#include "../core/global.h"
#include "../core/hash.h"

// All game shapes use the same scoring setting. The rules text is part of
// the SGF, GTP and JSON formats. Board shape determines how a player wins.
struct Rules {
  static Rules parseRules(const std::string& str);
  static bool tryParseRules(const std::string& str, Rules& buf);
  static Rules parseRule(const std::string& key, const std::string& value);

  friend std::ostream& operator<<(std::ostream& out, const Rules& rules);
  std::string toString() const { return "scoreAREA"; }
  std::string toStringMaybeNice() const { return "TrompTaylor"; }
  std::string toJsonString() const { return R"({"scoring":"AREA"})"; }

  static const Hash128 ZOBRIST_SCORING_RULE_HASH;
};

#endif  // GAME_RULES_H_
