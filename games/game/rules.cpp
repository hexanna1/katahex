#include "../game/rules.h"

#include "../external/nlohmann_json/json.hpp"

using namespace std;
using json = nlohmann::json;

ostream& operator<<(ostream& out, const Rules& rules) {
  return out << rules.toString();
}

static void parseScoringRule(const string& value) {
  if(value != "AREA")
    throw IOError("Rules::parseScoringRule: Invalid scoring rule: " + value);
}

Rules Rules::parseRule(const string& k, const string& v) {
  string key = Global::trim(k);
  if(key != "score" && key != "scoring")
    throw IOError("Unknown rules option: " + key);
  parseScoringRule(Global::trim(Global::toUpper(v)));
  return Rules();
}

Rules Rules::parseRules(const string& sOrig) {
  string lowercased = Global::trim(Global::toLower(sOrig));

  if(lowercased == "tromp-taylor" || lowercased == "tromp_taylor" || lowercased == "tromp taylor" || lowercased == "tromptaylor") {
    return Rules();
  }
  else if(sOrig.length() > 0 && sOrig[0] == '{') {
    try {
      json input = json::parse(sOrig);
      for(json::iterator iter = input.begin(); iter != input.end(); ++iter) {
        string key = iter.key();
        if(key == "score" || key == "scoring")
          parseScoringRule(iter.value().get<string>());
        else
          throw IOError("Unknown rules option: " + key);
      }
    }
    catch(nlohmann::detail::exception&) {
      throw IOError("Could not parse rules: " + sOrig);
    }
  }

  //Compact rules string used in SGF.
  else {
    string s = Global::trim(sOrig);
    if(s.compare(0,7,"scoring") == 0)
      s = s.substr(7);
    else if(s.compare(0,5,"score") == 0)
      s = s.substr(5);
    else
      throw IOError("Could not parse rules: " + sOrig);
    parseScoringRule(Global::trim(s));
  }

  return Rules();
}

bool Rules::tryParseRules(const string& str, Rules& buf) {
  try { buf = parseRules(str); }
  catch(const StringError&) { return false; }
  return true;
}

const Hash128 Rules::ZOBRIST_SCORING_RULE_HASH = Hash128(0xf9d01b9ea312b173ULL, 0x10ef224864dedbd3ULL);
