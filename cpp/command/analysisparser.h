#ifndef COMMAND_ANALYSISPARSER_H_
#define COMMAND_ANALYSISPARSER_H_

#include "../external/nlohmann_json/json.hpp"
#include "../game/board.h"
#include "../game/rules.h"
#include "../search/searchparams.h"

#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>

class AnalysisRequestParser {
  using Json = nlohmann::json;
  using ReportError = std::function<void(const std::string&, const std::string&, const std::string&)>;
  const Json& input;
  const std::string& id;
  ReportError reportError;

  bool fail(const std::string& field, const std::string& message) const {
    reportError(id,field,message);
    return false;
  }

  static bool readInteger(const Json& value, int64_t& out) {
    if(!value.is_number_integer())
      return false;
    // Converting an unsigned JSON integer to int64_t can wrap before the range check.
    if(value.is_number_unsigned() && value.get<uint64_t>() > (uint64_t)std::numeric_limits<int64_t>::max())
      return false;
    out = value.get<int64_t>();
    return true;
  }

  bool integer(const Json& dict, const char* field, int64_t& out, int64_t min, int64_t max, const char* error) const {
    int64_t x;
    if(!readInteger(dict[field],x) || x < min || x > max)
      return fail(field,error);
    out = x;
    return true;
  }

  bool player(const Json& dict, const char* field, Player& out) const {
    const Json& value = dict[field];
    if(!value.is_string() || !PlayerIO::tryParsePlayer(value.get_ref<const std::string&>(),out) ||
       (out != P_BLACK && out != P_WHITE))
      return fail(field,"Must be \"b\" or \"w\"");
    return true;
  }

  bool location(const Board& board, const char* field, const std::string& s, bool allowPass, Loc& loc) const {
    if(!Location::tryOfString(s,board,loc) || (!allowPass && loc == Board::PASS_LOC) || loc == Board::NULL_LOC)
      return fail(field,"Could not parse board location: " + s);
    return true;
  }

  bool locations(const Board& board, const Json& dict, const char* field, std::vector<Loc>& out) const {
    const char* error = "Must be an array of GTP board vertices";
    const Json& list = dict[field];
    if(!list.is_array())
      return fail(field,error);
    out.clear();
    for(const Json& elt : list) {
      if(!elt.is_string())
        return fail(field,error);
      Loc loc;
      if(!location(board,field,elt.get_ref<const std::string&>(),true,loc))
        return false;
      out.push_back(loc);
    }
    return true;
  }

  bool moves(const Board& board, const char* field, std::vector<Move>& out, bool allowPass) const {
    const char* error = "Must be an array of pairs of the form: [\"b\" or \"w\", GTP board vertex]";
    const Json& list = input[field];
    if(!list.is_array())
      return fail(field,error);
    for(const Json& pair : list) {
      if(!pair.is_array() || pair.size() != 2 || !pair[0].is_string() || !pair[1].is_string())
        return fail(field,error);
      const auto& color = pair[0].get_ref<const std::string&>();
      Player pla;
      if(!PlayerIO::tryParsePlayer(color,pla))
        return fail(field,"Could not parse player: " + color);
      Loc loc;
      if(!location(board,field,pair[1].get_ref<const std::string&>(),allowPass,loc))
        return false;
      out.emplace_back(loc,pla);
    }
    return true;
  }

  // Turn lists also accept integer-valued JSON floats.
  template<typename Int>
  static bool integerArray(const Json& value, std::vector<Int>& out) {
    out.clear();
    if(!value.is_array())
      return false;
    for(const Json& elt : value) {
      int64_t x;
      if(elt.is_number_float()) {
        double d = elt.get<double>();
        // Check against exact bounds before converting. INT64_MAX rounds up as a double.
        if(!std::isfinite(d) || d != std::floor(d) || d < -0x1p63 || d >= 0x1p63)
          return false;
        x = (int64_t)d;
      }
      else if(!readInteger(elt,x))
        return false;
      if(x < std::numeric_limits<Int>::min() || x > std::numeric_limits<Int>::max())
        return false;
      out.push_back((Int)x);
    }
    return true;
  }

 public:
  AnalysisRequestParser(const Json& request, const std::string& requestId, ReportError onError)
    : input(request), id(requestId), reportError(std::move(onError)) {}

  struct RequestTarget {
    std::optional<std::string> id;
    // Omitted selects all turns. An empty list selects none.
    std::optional<std::set<int>> turns;

    bool matches(const std::string& requestId, int turn) const {
      return (!id || *id == requestId) && (!turns || turns->count(turn) > 0);
    }
  };

  bool actionTarget(const std::string& action, RequestTarget& target) const {
    const bool focus = action == "set_focus";
    if(action != "terminate_all") {
      const char* field = focus ? "targetId" : "terminateId";
      auto it = input.find(field);
      if(it == input.end() || !it->is_string())
        return fail(field,"Requests for a " + action + " action must have a string \"" + field + "\" field");
      target.id = it->get<std::string>();
    }

    if(input.contains("turnNumbers")) {
      std::vector<int> turns;
      if(!integerArray(input["turnNumbers"],turns))
        return fail("turnNumbers",focus
          ? "If provided, must be an array of integers indicating turns to refocus"
          : "If provided, must be an array of integers indicating turns to terminate");
      target.turns.emplace(turns.begin(),turns.end());
    }
    return true;
  }

  bool number(const char* field, double& out, double min, double max, const char* error) const {
    const Json& value = input[field];
    if(!value.is_number())
      return fail(field,error);
    const double x = value.get<double>();
    if(!std::isfinite(x) || x < min || x > max)
      return fail(field,error);
    out = x;
    return true;
  }

  bool optionalBool(const char* field, bool& out) const {
    auto it = input.find(field);
    if(it == input.end())
      return true;
    if(!it->is_boolean())
      return fail(field,"Must be a boolean");
    out = it->get<bool>();
    return true;
  }

  bool boardSize(int& x, int& y, int nnXLen, int nnYLen, bool requireExact) const {
    // Resolve buffer limits here so a bad request cannot stop the search worker.
    auto dimension = [&](const char* field, int limit, int& size) {
      const std::string error = requireExact
        ? "Must equal the configured neural net size of " + Global::intToString(limit)
        : "Must provide an integer from 2 to " + Global::intToString(limit);
      if(!input.contains(field))
        return fail(field,error);
      int64_t value;
      if(!integer(input,field,value,requireExact ? limit : 2,limit,error.c_str()))
        return false;
      size = (int)value;
      return true;
    };
    return dimension("boardXSize",nnXLen,x) && dimension("boardYSize",nnYLen,y);
  }

  bool position(const Board& board, std::vector<Move>& placements, std::vector<Move>& history, Player& initialPlayer) const {
    if(input.contains("initialStones") && !moves(board,"initialStones",placements,false))
      return false;
    if(!input.contains("moves"))
      return fail("moves","Must specify an array of [player,location] pairs");
    if(!moves(board,"moves",history,true))
      return false;
    return !input.contains("initialPlayer") || player(input,"initialPlayer",initialPlayer);
  }

  bool turns(std::vector<bool>& shouldAnalyze, std::map<int,int64_t>& priorities) const {
    std::vector<int> turns;
    if(input.contains("analyzeTurns")) {
      if(!integerArray(input["analyzeTurns"],turns))
        return fail("analyzeTurns","Must specify an array of integers indicating turns to analyze");
      for(int turn : turns) {
        if(turn < 0 || (size_t)turn >= shouldAnalyze.size())
          return fail("analyzeTurns","Invalid turn number: " + Global::intToString(turn));
        shouldAnalyze[turn] = true;
      }
    }
    else
      shouldAnalyze.back() = true;

    if(input.contains("priorities")) {
      std::vector<int64_t> values;
      if(!integerArray(input["priorities"],values))
        return fail("priorities","Must specify an array of integers indicating priorities");
      if(!input.contains("analyzeTurns"))
        return fail("priorities","Can only specify when also specifying analyzeTurns");
      if(values.size() != turns.size())
        return fail("priorities","Must be of matching length to analyzeTurns");
      for(size_t i = 0; i<values.size(); i++) {
        if(values[i] < -0x3FFFffffFFFFffffLL || values[i] > 0x3FFFffffFFFFffffLL)
          return fail("priorities","Invalid priority: " + Global::int64ToString(values[i]));
        priorities[turns[i]] = values[i];
      }
    }
    return true;
  }

  bool rules(Rules& out) const {
    auto it = input.find("rules");
    if(it == input.end() || (!it->is_string() && !it->is_object()))
      return fail("rules","Must specify rules string, such as \"chinese\" or \"tromp-taylor\", or a JSON object with detailed rules parameters.");
    const std::string s = it->is_string() ? it->get<std::string>() : it->dump();
    if(!Rules::tryParseRules(s,out))
      return fail("rules","Could not parse rules: " + s);
    return true;
  }

  bool searchParams(SearchParams& params, int& pvLen) const {
    if(input.contains("maxVisits") && !integer(input,"maxVisits",params.maxVisits,1,(int64_t)1 << 50,"Must be an integer from 1 to 2^50"))
      return false;
    if(input.contains("analysisPVLen")) {
      int64_t len;
      if(!integer(input,"analysisPVLen",len,1,1000,"Must be an integer from 1 to 1000"))
        return false;
      pvLen = (int)len;
    }
    if(input.contains("rootFpuReductionMax") &&
       !number("rootFpuReductionMax",params.rootFpuReductionMax,0.0,2.0,"Must be a number from 0.0 to 2.0"))
      return false;
    if(input.contains("rootPolicyTemperature")) {
      if(!number("rootPolicyTemperature",params.rootPolicyTemperature,0.01,100.0,"Must be a number from 0.01 to 100.0"))
        return false;
      params.rootPolicyTemperatureEarly = params.rootPolicyTemperature;
    }
    return true;
  }

  bool reports(bool& enabled, double& every, double& first) const {
    const char* error = "Must be number of seconds from 0.001 to 1000000.0";
    if(input.contains("reportDuringSearchEvery")) {
      if(!number("reportDuringSearchEvery",every,0.001,1000000.0,error))
        return false;
      enabled = true;
      first = every;
    }
    if(input.contains("firstReportDuringSearchAfter")) {
      if(!number("firstReportDuringSearchAfter",first,0.001,1000000.0,error))
        return false;
      enabled = true;
    }
    return true;
  }

  bool priority(int64_t& out) const {
    if(!input.contains("priority"))
      return true;
    if(input.contains("priorities"))
      return fail("priority","Cannot specify both priority and priorities");
    return integer(input,"priority",out,-0x3FFFffffFFFFffffLL,0x3FFFffffFFFFffffLL,"Must be a number between -2^62 and 2^62");
  }

  bool moveRestrictions(const Board& board, std::vector<int>& black, std::vector<int>& white) const {
    const bool allow = input.contains("allowMoves");
    if(!allow && !input.contains("avoidMoves"))
      return true;
    if(allow && input.contains("avoidMoves"))
      return fail("allowMoves","Cannot specify both allowMoves and avoidMoves");

    const char* field = allow ? "allowMoves" : "avoidMoves";
    const char* error = "Must be a list of dicts with subfields 'player', 'moves', 'untilDepth'";
    const Json& list = input[field];
    if(!list.is_array())
      return fail(field,error);
    if(allow && list.size() > 2)
      return fail(field,"Currently allowMoves only allows at most one entry per player");

    for(const Json& entry : list) {
      if(!entry.contains("player") || !entry.contains("moves") || !entry.contains("untilDepth"))
        return fail(field,error);
      Player pla;
      std::vector<Loc> locs;
      int64_t depth;
      if(!player(entry,"player",pla) || !locations(board,entry,"moves",locs) ||
         !integer(entry,"untilDepth",depth,1,1000000000,"Must be a positive integer"))
        return false;

      auto& until = pla == P_BLACK ? black : white;
      if(allow && !until.empty())
        return fail(field,"Cannot specify allowMoves more than once for the same player");
      until.resize(Board::MAX_ARR_SIZE,allow ? (int)depth : 0);
      for(Loc loc : locs)
        until[loc] = allow ? 0 : (int)depth;
    }
    return true;
  }

  bool focus(const Board& board, std::vector<Loc>& locs, std::vector<double>& weights, double& prob) const {
    if(input.contains("focusMoves") && !locations(board,input,"focusMoves",locs))
      return false;
    return focusSettings(locs.size(),weights,prob);
  }

  bool focusUpdate(std::vector<std::string>& moves, std::vector<double>& weights, double& prob) const {
    if(input.contains("focusMoves")) {
      try {
        moves = input["focusMoves"].get<std::vector<std::string>>();
      }
      catch(const Json::exception&) {
        return fail("focusMoves","Must be an array of GTP board vertices");
      }
    }
    return focusSettings(moves.size(),weights,prob);
  }

  bool focusLocations(const Board& board, const std::vector<std::string>& moves, std::vector<Loc>& locs) const {
    for(const auto& move : moves) {
      Loc loc;
      if(!location(board,"focusMoves",move,true,loc))
        return false;
      locs.push_back(loc);
    }
    return true;
  }

 private:
  bool focusSettings(size_t numMoves, std::vector<double>& weights, double& prob) const {
    if(input.contains("focusWeights")) {
      if(!focusWeights(numMoves,weights))
        return false;
    }
    else
      weights.assign(numMoves,1.0);
    return !input.contains("focusProb") || number("focusProb",prob,0.0,1.0,"Must be a number from 0.0 to 1.0");
  }

  bool focusWeights(size_t numMoves, std::vector<double>& out) const {
    const char* error = "Must be an array of positive numbers with the same length as focusMoves";
    const Json& weights = input["focusWeights"];
    if(!weights.is_array() || weights.size() != numMoves)
      return fail("focusWeights",error);
    out.clear();
    for(const Json& elt : weights) {
      if(!elt.is_number())
        return fail("focusWeights",error);
      const double weight = elt.get<double>();
      if(!std::isfinite(weight) || weight <= 0.0)
        return fail("focusWeights",error);
      out.push_back(weight);
    }
    return true;
  }
};

#endif
