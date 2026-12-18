#include "../core/config_parser.h"
#include "../core/global.h"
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
#include <thread>

using namespace std;
using json = nlohmann::json;

namespace {

string humanColumn(int x) {
  string s;
  int value = x + 1;
  while(value > 0) {
    value -= 1;
    s.push_back((char)('a' + value % 26));
    value /= 26;
  }
  reverse(s.begin(),s.end());
  return s;
}

int parseHumanColumn(const string& s, size_t end) {
  int value = 0;
  for(size_t i = 0; i < end; i++) {
    char c = s[i];
    if(c >= 'A' && c <= 'Z')
      c = (char)(c - 'A' + 'a');
    if(c < 'a' || c > 'z')
      throw StringError("Invalid move: " + s);
    if(value > Board::MAX_LEN)
      throw StringError("Invalid move: " + s);
    value = value * 26 + (c - 'a' + 1);
  }
  return value - 1;
}

Loc parseHumanMove(const string& token, const Board& board) {
  size_t split = 0;
  while(split < token.size() && ((token[split] >= 'a' && token[split] <= 'z') || (token[split] >= 'A' && token[split] <= 'Z')))
    split += 1;
  if(split == 0 || split >= token.size())
    throw StringError("Invalid move: " + token);
  int x = parseHumanColumn(token,split);
  int row;
  if(!Global::tryStringToInt(token.substr(split),row))
    throw StringError("Invalid move: " + token);
  if(x < 0 || x >= board.x_size || row < 1 || row > board.y_size)
    throw StringError("Move out of bounds: " + token);
  return Location::getLoc(x,row-1,board.x_size);
}


string humanMove(Loc loc, const Board& board) {
  if(loc == Board::PASS_LOC)
    return "pass";
  int x = Location::getX(loc,board.x_size);
  int y = Location::getY(loc,board.x_size);
  return humanColumn(x) + Global::intToString(y + 1);
}

void parsePosition(
  const json& request, BoardShape boardShape, const Rules& rules,
  Board& board, BoardHistory& hist, Player& nextPla
) {
  const int boardSize = request.at("boardSize").get<int>();
  const json& moves = request.at("moves");
  board = Board(boardSize,boardSize,boardShape);
  nextPla = P_BLACK;
  hist.clear(board,nextPla,rules);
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
    nextPla = getOpp(pla);
  }
}

static json evaluatePosition(
  const json& request, BoardShape boardShape, const Rules& rules,
  const SearchParams& params, NNEvaluator* nnEval
) {
  const json& id = request.at("id");
  Board board;
  BoardHistory hist;
  Player nextPla;
  parsePosition(request,boardShape,rules,board,hist,nextPla);

  MiscNNInputParams nnInputParams;
  nnInputParams.playoutDoublingAdvantage =
    (params.playoutDoublingAdvantagePla == C_EMPTY || params.playoutDoublingAdvantagePla == nextPla) ?
    params.playoutDoublingAdvantage : -params.playoutDoublingAdvantage;
  nnInputParams.symmetry = 0;

  NNResultBuf buf;
  const bool skipCache = true;
  nnEval->evaluate(board,hist,nextPla,nnInputParams,buf,skipCache);
  const NNOutput& output = *buf.result;

  json ret;
  ret["id"] = id;
  ret["winrate"] = output.whiteLossProb + output.whiteNoResultProb / 2.0;
  if(boardShape == BoardShape::Yavalath)
    ret["drawrate"] = output.whiteNoResultProb;
  ret["policy"] = json::object();
  for(int y = 0; y < board.y_size; y++) {
    for(int x = 0; x < board.x_size; x++) {
      const Loc loc = Location::getLoc(x,y,board.x_size);
      const int pos = NNPos::locToPos(loc,board.x_size,output.nnXLen,output.nnYLen);
      const float prior = output.policyProbs[pos];
      if(board.colors[loc] == C_EMPTY && std::isfinite(prior))
        ret["policy"][humanMove(loc,board)] = std::max(0.0f,prior);
    }
  }
  const int passPos = NNPos::locToPos(Board::PASS_LOC,board.x_size,output.nnXLen,output.nnYLen);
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
  const BoardShape boardShape = cfg.contains("boardShape") ? BoardShapeIO::parse(cfg.getString("boardShape")) : Board::DEFAULT_SHAPE;
  Rules rules = Setup::loadSingleRules(cfg);
  SearchParams params = Setup::loadSingleParams(cfg,Setup::SETUP_FOR_GTP);
  if(numWorkers == 0)
    numWorkers = params.numThreads;
  if(numWorkers <= 0 || numWorkers > 16384)
    throw StringError("Invalid number of workers: " + Global::intToString(numWorkers));

  Setup::initializeSession(cfg);
  const int maxConcurrentEvals = numWorkers * 2 + 16;
  const int expectedConcurrentEvals = numWorkers;
  const int defaultMaxBatchSize = std::max(8,((numWorkers+3)/4)*4);
  const bool defaultRequireExactNNLen = false;
  const bool disableFP16 = false;
  NNEvaluator* nnEval = Setup::initializeNNEvaluator(
    modelFile,modelFile,"",cfg,logger,seedRand,maxConcurrentEvals,expectedConcurrentEvals,
    boardSize,boardSize,defaultMaxBatchSize,defaultRequireExactNNLen,disableFP16,
    Setup::SETUP_FOR_GTP
  );
  bool rulesWereSupported;
  rules = nnEval->getSupportedRules(rules,rulesWereSupported);
  if(!rulesWereSupported) {
    delete nnEval;
    NeuralNet::globalCleanup();
    throw StringError("Configured rules are not supported by the neural net");
  }
  atomic<bool> hadError(false);
  auto evaluateBatch = [&](const vector<string>& positions) {
    if(positions.empty())
      return;
    vector<string> outputs(positions.size());
    atomic<size_t> nextIndex(0);
    vector<thread> workers;
    const int batchWorkers = min<int>(numWorkers,positions.size());
    workers.reserve(batchWorkers);
    for(int threadIdx = 0; threadIdx < batchWorkers; threadIdx++) {
      workers.emplace_back([&]() {
        while(true) {
          size_t idx = nextIndex.fetch_add(1,std::memory_order_relaxed);
          if(idx >= positions.size())
            break;
          json request;
          try {
            request = json::parse(positions[idx]);
            outputs[idx] = evaluatePosition(request,boardShape,rules,params,nnEval).dump();
          }
          catch(const exception& e) {
            hadError.store(true,std::memory_order_relaxed);
            json ret;
            ret["id"] = request.contains("id") ? request.at("id") : json(nullptr);
            ret["error"] = e.what();
            outputs[idx] = ret.dump();
          }
        }
      });
    }
    for(thread& worker: workers)
      worker.join();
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

  delete nnEval;
  NeuralNet::globalCleanup();
  return hadError.load(std::memory_order_relaxed) ? 1 : 0;
}
