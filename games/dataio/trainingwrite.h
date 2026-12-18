#ifndef DATAIO_TRAINING_WRITE_H_
#define DATAIO_TRAINING_WRITE_H_

#include "../dataio/numpywrite.h"
#include "../neuralnet/nninputs.h"

#include <atomic>
#include <memory>

STRUCT_NAMED_PAIR(Loc,loc,int16_t,policyTarget,PolicyTargetMove);

// Values are stored from White's perspective until the row is written.
struct ValueTargets {
  float win = 0;
  float loss = 0;
  float noResult = 0;
};

struct NNRawStats {
  double whiteWinLoss = 0;
  double policyEntropy = 0;
};

struct SearchTargets {
  int64_t unreducedNumVisits = 0;
  std::vector<PolicyTargetMove> policy;
  double policySurprise = 0;
  double policyEntropy = 0;
  double searchEntropy = 0;
  NNRawStats nnRawStats;
  float targetWeight = 1.0f;
};

struct SidePosition {
  Board board;
  BoardHistory hist;
  Player pla;
  SearchTargets targets;
  ValueTargets whiteValueTargets;
  int numNeuralNetChangesSoFar;

  SidePosition(const Board& b, const BoardHistory& h, Player p, int changes)
    :board(b), hist(h), pla(p), numNeuralNetChangesSoFar(changes) {}
};

STRUCT_NAMED_PAIR(std::string,name,int,turnIdx,ChangedNeuralNet);

struct FinishedGameData {
  std::string bName;
  std::string wName;

  Board startBoard; //Board as of the end of startHist, beginning of training period
  BoardHistory startHist; //Board history as of start of training period
  BoardHistory endHist; //Board history as of end of training period
  Player startPla = P_BLACK; //Player to move as of end of startHist.
  Hash128 gameHash;

  Player playoutDoublingAdvantagePla = P_BLACK;
  double playoutDoublingAdvantage = 0;

  double policyLocalFocusPow = 0;  // pow=0 means not localized
  double policyLocalFocusDist = 5.0;

  bool hitTurnLimit = false;

  //Metadata about how the game was initialized
  int mode = MODE_NORMAL;

  // Matches record visits and values for SGF. Selfplay also records policy and a final result.
  bool hasFullData = false;
  std::vector<SearchTargets> targetsByTurn;
  std::vector<ValueTargets> whiteValueTargetsByTurn;
  std::vector<float> targetWeightByTurnUnrounded;
  std::vector<std::unique_ptr<SidePosition>> sidePositions;
  std::vector<ChangedNeuralNet> changedNeuralNets;

  double bTimeUsed = 0;
  double wTimeUsed = 0;
  int bMoveCount = 0;
  int wMoveCount = 0;

  static constexpr int MODE_NORMAL = 0;
  static constexpr int MODE_SGFPOS = 4;
  static constexpr int MODE_HINTPOS = 5;
  static constexpr int MODE_ASYM = 7;
};

struct TrainingWriteBuffers {
  int maxRows;
  int dataXLen;
  int dataYLen;
  int packedBoardArea;

  int curRows;
  std::vector<float> binaryInputNCHWUnpacked;

  //Input feature planes that have spatial extent, all of which happen to be binary.
  //Packed bitwise, with each (HW) zero-padded to a round byte.
  //Within each byte, bits are packed bigendianwise, since that's what numpy's unpackbits will expect.
  NumpyBuffer<uint8_t> binaryInputNCHWPacked;
  //Input features that are global.
  NumpyBuffer<float> globalInputNC;

  // Current and next move visit targets, each including a pass entry.
  NumpyBuffer<int16_t> policyTargetsNCMove;

  // Channels 0-19 hold the final, three TD, and immediate win/loss/no-result triples
  // from the player-to-move perspective, each padded to four entries.
  // 22 holds variance timing, 25/26/28/33 the row, policy and future position weights.
  // 30-32 hold surprise and entropies, 36-40 the history mask, 41-46 the game identifier.
  // 48-56 describe the game and turn, 57/59/60 the raw win-loss, entropy and search visits.
  NumpyBuffer<float> globalTargetsNC;
  NumpyBuffer<int8_t> scoreDistrN;

  // Planes 2 and 3 are the positions 8 and 32 turns ahead. Other planes and scoreDistrN are zero.
  NumpyBuffer<int8_t> valueTargetsNCHW;

  TrainingWriteBuffers(int maxRows, int dataXLen, int dataYLen);

  TrainingWriteBuffers(const TrainingWriteBuffers&) = delete;
  TrainingWriteBuffers& operator=(const TrainingWriteBuffers&) = delete;

  void clear();

  void addRow(
    const Board& board, const BoardHistory& hist, Player nextPlayer,
    const SearchTargets& targets, const SearchTargets* nextTargets,
    const ValueTargets* whiteValues, int numValues,
    bool isSidePosition,
    int numNeuralNetsBehindLatest,
    const FinishedGameData& data,
    Rand& rand
  );

  void writeToZipFile(const std::string& fileName);
  void writeToTextOstream(std::ostream& out);

};

class TrainingDataWriter {
 public:
  TrainingDataWriter(const std::string& outputDir, int maxRowsPerFile, double firstFileMinRandProp, int dataXLen, int dataYLen, const std::string& randSeed);
  TrainingDataWriter(std::ostream* debugOut, int maxRowsPerFile, double firstFileMinRandProp, int dataXLen, int dataYLen, int onlyWriteEvery, const std::string& randSeed);
  TrainingDataWriter(const std::string& outputDir, std::ostream* debugOut, int maxRowsPerFile, double firstFileMinRandProp, int dataXLen, int dataYLen, int onlyWriteEvery, const std::string& randSeed);

  void writeGame(const FinishedGameData& data);
  void flushIfNonempty();
  bool flushIfNonempty(std::string& resultingFilename);

  bool isEmpty() const;
  int64_t numRowsWritten() const;
 private:
  std::string outputDir;
  Rand rand;
  TrainingWriteBuffers writeBuffers;

  std::ostream* debugOut;
  int debugOnlyWriteEvery;
  std::atomic<int64_t> rowCount;

  bool isFirstFile;
  int firstFileMaxRows;

  void writeAndClearIfFull();

};


#endif  // DATAIO_TRAININGWRITE_H_
