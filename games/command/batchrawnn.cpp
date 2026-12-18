#include "../core/config_parser.h"
#include "../core/global.h"
#include "../core/parallel.h"
#include "../game/board.h"
#include "../game/boardhistory.h"
#include "../neuralnet/nneval.h"
#include "../program/setup.h"
#include "../command/commandline.h"
#include "../main.h"

#include "../external/nlohmann_json/json.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>

using namespace std;
using json = nlohmann::json;

namespace {

Loc parseHumanMove(const string& token, const Board& board) {
  size_t split = 0;
  int x;
  if(!Location::tryParseHumanColumn(token,split,x) || split >= token.size())
    throw StringError("Invalid move: " + token);
  int row;
  if(!Global::tryStringToInt(token.substr(split),row))
    throw StringError("Invalid move: " + token);
  if(x < 0 || x >= board.x_size || row < 1 || row > board.y_size)
    throw StringError("Move out of bounds: " + token);
  return Location::getLoc(x,row-1,board.x_size);
}

json evaluatePosition(
  const json& request, BoardShape boardShape, const Rules& rules,
  const SearchParams& params, NNEvaluator& nnEval
) {
  const json& id = request.at("id");
  const int boardSize = request.at("boardSize").get<int>();
  const json& moves = request.at("moves");
  Board board(boardSize,boardSize,boardShape);
  BoardHistory hist(board,P_BLACK,rules);
  if(!moves.is_array() || moves.size() >= Board::MAX_ARR_SIZE)
    throw StringError("Invalid position move list");
  for(const auto& move: moves) {
    const string side = move.at(0).get<string>();
    if(side != "B" && side != "W")
      throw StringError("Invalid player: " + side);
    const Player pla = side == "B" ? P_BLACK : P_WHITE;
    const string token = move.at(1).get<string>();
    const Loc loc = token == "pass" ? Board::PASS_LOC : parseHumanMove(token,board);
    if(!hist.makeBoardMoveTolerant(board,loc,pla))
      throw StringError("Illegal move in position: " + token);
  }

  const auto result = nnEval.evaluateRaw(
    board,hist,hist.presumedNextMovePla,0,params.playoutDoublingAdvantagePla,params.playoutDoublingAdvantage
  );
  const NNOutput& output = *result;
  json ret;
  ret["id"] = id;
  ret["winrate"] = output.whiteLossProb + output.whiteNoResultProb / 2.0;
  if(boardShape == BoardShape::Yavalath)
    ret["drawrate"] = output.whiteNoResultProb;
  ret["policy"] = json::object();
  for(int y = 0; y < board.y_size; y++) {
    for(int x = 0; x < board.x_size; x++) {
      const Loc loc = Location::getLoc(x,y,board.x_size);
      const int pos = NNPos::xyToPos(x,y,output.nnXLen);
      const float prior = output.policyProbs[pos];
      if(board.colors[loc] == C_EMPTY && std::isfinite(prior))
        ret["policy"][Location::humanColumn(x) + Global::intToString(y+1)] = std::max(0.0f,prior);
    }
  }
  const int passPos = NNPos::getPassPos(output.nnXLen,output.nnYLen);
  const float pass = output.policyProbs[passPos];
  if(pass >= 0 && std::isfinite(pass))
    ret["policy"]["pass"] = pass;
  return ret;
}

}

int MainCmds::batchrawnn(const vector<string>& args) {
  Board::initHash();
  Rand seedRand;

  ConfigParser cfg;
  string modelFile;
  int boardSize;
  int numWorkers;
  bool streamMode;
  try {
    KataGoCommandLine cmd("Evaluate JSON-lines board histories using native neural-net batching.");
    cmd.addConfigFileArg("","gtp_example.cfg");
    cmd.addModelFileArg();
    cmd.setShortUsageArgLimit();
    cmd.addOverrideConfigArg();
    TCLAP::ValueArg<int> boardSizeArg("","board-size","Maximum board side length or developed tensor length for Bent-Y",true,0,"SIZE");
    TCLAP::ValueArg<int> workersArg("","workers","Number of concurrent evaluator calls; defaults to numSearchThreads",false,0,"THREADS");
    TCLAP::SwitchArg streamArg("","stream","Evaluate blank-line-delimited batches without reloading the model",false);
    cmd.add(boardSizeArg);
    cmd.add(workersArg);
    cmd.add(streamArg);
    cmd.parseArgs(args);
    modelFile = cmd.getModelFile();
    boardSize = boardSizeArg.getValue();
    numWorkers = workersArg.getValue();
    streamMode = streamArg.getValue();
    cmd.getConfig(cfg);
  }
  catch(TCLAP::ArgException& e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }

  if(boardSize < 2 || boardSize > Board::MAX_LEN)
    throw StringError("Invalid board size: " + Global::intToString(boardSize));

  Logger logger(nullptr,false,true);
  const BoardShape boardShape = Setup::loadBoardShape(cfg);
  const Rules rules = Setup::loadSingleRules(cfg);
  SearchParams params = Setup::loadSingleParams(cfg,Setup::SETUP_FOR_GTP);
  if(numWorkers == 0)
    numWorkers = params.numThreads;
  if(numWorkers <= 0 || numWorkers > 16384)
    throw StringError("Invalid number of workers: " + Global::intToString(numWorkers));

  unique_ptr<NNEvaluator> nnEval(Setup::initializeNNEvaluator(
    modelFile,modelFile,cfg,logger,seedRand,numWorkers,
    Setup::loadNNBufferConfig(cfg,boardSize,boardSize,false),Setup::SETUP_FOR_GTP
  ));
  atomic<bool> hadError(false);
  auto evaluateBatch = [&](const vector<string>& positions) {
    if(positions.empty())
      return;
    vector<string> outputs(positions.size());
    const int batchWorkers = (int)min<size_t>(numWorkers,positions.size());
    Parallel::iterRange(batchWorkers,positions.size(),[&](int, size_t idx) {
      json request;
      try {
        request = json::parse(positions[idx]);
        outputs[idx] = evaluatePosition(request,boardShape,rules,params,*nnEval).dump();
      }
      catch(const exception& e) {
        hadError.store(true,std::memory_order_relaxed);
        json ret;
        ret["id"] = request.contains("id") ? request.at("id") : json(nullptr);
        ret["error"] = e.what();
        outputs[idx] = ret.dump();
      }
    });
    for(const string& output: outputs)
      cout << output << endl;
    cout.flush();
  };

  vector<string> positions;
  string line;
  while(getline(cin,line)) {
    line = Global::trim(line);
    if(line.length() > 0) {
      positions.push_back(std::move(line));
      continue;
    }
    if(streamMode) {
      evaluateBatch(positions);
      positions.clear();
    }
  }
  evaluateBatch(positions);

  return hadError.load(std::memory_order_relaxed) ? 1 : 0;
}
