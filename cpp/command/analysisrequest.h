#ifndef COMMAND_ANALYSISREQUEST_H_
#define COMMAND_ANALYSISREQUEST_H_

#include "../command/analysisparser.h"
#include "../search/asyncbot.h"

// Options shared by all turns of one analysis request.
struct AnalysisOptions {
  std::string id;
  int64_t priority = 0;
  SearchParams params;
  Player perspective;
  int analysisPVLen;
#ifndef KATAHEX
  bool includeOwnership = false;
  bool includeOwnershipStdev = false;
  bool includeMovesOwnership = false;
  bool includeMovesOwnershipStdev = false;
  bool includeNoResultValue = false;
#endif
  bool includePolicy = false;
  bool includePVVisits = false;
  bool reportDuringSearch = false;
  double reportDuringSearchEvery = 1e30;
  double firstReportDuringSearchAfter = 1e30;

  std::vector<int> avoidMoveUntilByLocBlack;
  std::vector<int> avoidMoveUntilByLocWhite;
  static constexpr double DEFAULT_FOCUS_PROB = 0.5;
  std::vector<Loc> focusMoves;
  std::vector<double> focusWeights;
  double focusProb = DEFAULT_FOCUS_PROB;
};

struct AnalyzeRequest : AnalysisOptions {
  int64_t internalId;
  int turnNumber;
  Board board;
  BoardHistory hist;
  Player nextPla;

  // Once popped, the worker owns the response. A nonnegative status identifies the searching bot.
  static constexpr int STATUS_IN_QUEUE = -1;
  static constexpr int STATUS_POPPED = -2;
  static constexpr int STATUS_TERMINATED = -3;
  std::atomic<int> status{STATUS_IN_QUEUE};

  AnalyzeRequest(const AnalysisOptions& options, int64_t internalId_, int turn, int64_t turnPriority,
                 const Board& board_, const BoardHistory& hist_, Player pla)
    :AnalysisOptions(options), internalId(internalId_), turnNumber(turn), board(board_), hist(hist_), nextPla(pla) {
    priority = turnPriority;
  }
};

inline bool updateAnalysisRequests(
  const std::string& action, const AnalysisRequestParser& parser,
  std::mutex& openRequestsMutex, const std::map<int64_t,AnalyzeRequest*>& openRequests,
  const std::vector<AsyncBot*>& bots, const std::function<void(const AnalyzeRequest*)>& reportNoAnalysis
) {
  AnalysisRequestParser::RequestTarget target;
  if(!parser.actionTarget(action,target))
    return false;

  bool focus = action == "set_focus";
  std::vector<std::string> moves;
  std::vector<double> weights;
  double prob = AnalysisOptions::DEFAULT_FOCUS_PROB;
  if(focus && !parser.focusUpdate(moves,weights,prob))
    return false;

  std::lock_guard<std::mutex> lock(openRequestsMutex);
  std::vector<std::pair<AnalyzeRequest*,std::vector<Loc>>> updates;
  for(const auto& entry : openRequests) {
    AnalyzeRequest* request = entry.second;
    if(!target.matches(request->id,request->turnNumber))
      continue;
    if(focus) {
      // Resolve every board before changing any request.
      updates.emplace_back(request,std::vector<Loc>());
      if(!parser.focusLocations(request->board,moves,updates.back().second))
        return false;
    }
    else {
      int prev = request->status.exchange(AnalyzeRequest::STATUS_TERMINATED,std::memory_order_acq_rel);
      if(prev == AnalyzeRequest::STATUS_IN_QUEUE)
        reportNoAnalysis(request);
      else if(prev >= 0)
        bots[prev]->stopWithoutWait();
    }
  }

  // The worker publishes its index before reading focus under this mutex. Either it sees the
  // new fields at startup or we see its index and can update the active search directly.
  for(auto& update : updates) {
    AnalyzeRequest* request = update.first;
    request->focusMoves = std::move(update.second);
    request->focusWeights = weights;
    request->focusProb = prob;
    int status = request->status.load(std::memory_order_acquire);
    if(status >= 0)
      bots[status]->setRootFocus(request->focusMoves,weights,prob);
  }
  return true;
}

#endif
