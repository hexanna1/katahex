#ifndef NEURALNET_NNINPUTS_H_
#define NEURALNET_NNINPUTS_H_

#include <array>
#include <memory>

#include "../core/global.h"
#include "../core/hash.h"
#include "../core/rand.h"
#include "../game/board.h"
#include "../game/boardhistory.h"
#include "../game/rules.h"
#include "../neuralnet/nnpos.h"

namespace NNInputs {
  constexpr int SYMMETRY_NOTSPECIFIED = -1;
  constexpr int SYMMETRY_ALL = -2;
}

struct MiscNNInputParams {
  double playoutDoublingAdvantage = 0.0;
  float nnPolicyTemperature = 1.0f;
  double policyLocalFocusPow = 0.0f;
  double policyLocalFocusDist = 5.0f;
  // An unspecified symmetry allows any cached view, or a default or random view on a miss.
  int symmetry = NNInputs::SYMMETRY_NOTSPECIFIED;

  static const Hash128 ZOBRIST_PLAYOUT_DOUBLINGS;
  static const Hash128 ZOBRIST_NN_POLICY_TEMP;
};

namespace NNInputs {

  Hash128 getHash(
    const Board& board, const BoardHistory& boardHistory, Player nextPlayer,
    const MiscNNInputParams& nnInputParams
  );

  void fillRow(
    const Board& board, const BoardHistory& boardHistory, Player nextPlayer,
    const MiscNNInputParams& nnInputParams, int nnXLen, int nnYLen, bool useNHWC, float* rowBin, float* rowGlobal
  );

}

struct NNOutput {
  Hash128 nnHash; //NNInputs - getHash

  //Initially from the perspective of the player to move at the time of the eval, fixed up later in nnEval.cpp
  //to be the value from white's perspective.
  //These three are categorical probabilities for each outcome.
  float whiteWinProb;
  float whiteLossProb;
  float whiteNoResultProb;

  //Expected arrival time of remaining game variance, in turns, weighted by variance
  float varTimeLeft;
  //A metric indicating the "typical" error in the winloss value or the score that the net expects, relative to the
  //short-term future MCTS value.
  float shorttermWinlossError;

  //Indexed by pos rather than loc
  //Values in here will be set to negative for illegal moves, including superko
  float policyProbs[NNPos::MAX_NN_POLICY_SIZE];

  int nnXLen;
  int nnYLen;

  //If not NULL, then contains policy with dirichlet noise or any other noise adjustments for this node
  float* noisedPolicyProbs;

  NNOutput(); //Does NOT initialize values
  NNOutput(const NNOutput& other);
  ~NNOutput();

  //Averages the others. Others must be nonempty and share the same nnHash (i.e. be for the same board, except if somehow the hash collides)
  //Does NOT carry over noisedPolicyProbs.
  NNOutput(const std::vector<std::shared_ptr<NNOutput>>& others);

  NNOutput& operator=(const NNOutput&);

  inline float* getPolicyProbsMaybeNoised() { return noisedPolicyProbs != NULL ? noisedPolicyProbs : policyProbs; }
  inline const float* getPolicyProbsMaybeNoised() const { return noisedPolicyProbs != NULL ? noisedPolicyProbs : policyProbs; }
  inline int getPos(Loc loc, const Board& board) const { return NNPos::locToPos(loc, board.x_size, nnXLen, nnYLen ); }
};

namespace SymmetryHelpers {
  //Symmetries are indexed by the 6 permutations of the 3 shape coordinates.
  //Yavalath uses sign-flipped odd permutations for long-diagonal reflections.
  //Yavalath adds central inversion at indices 6-11. Hex uses 0-1
  //for board symmetries and bit 2 for player-dependent NN transposition.
  constexpr int NUM_SYMMETRIES = 12;
  int numSymmetries(BoardShape shape);
  std::array<int,NUM_SYMMETRIES> sampleSymmetries(BoardShape shape, int numSamples, bool useCyclic, Rand& rand);

  constexpr int HEX_TRANSPOSE = 0x4;
  inline bool isHexTranspose(int symmetry) { return (symmetry & HEX_TRANSPOSE) != 0; }
  inline bool isHexRotation(int symmetry) { return (symmetry & 0x1) != 0; }

  //Y-family boards are square, but the NN buffer can have rectangular padding.
  //copyOutputsWithSymmetry performs the inverse of the requested symmetry.
  void copyInputsWithSymmetry(const float* src, float* dst, int nSize, int hSize, int wSize, int cSize, bool useNHWC, int symmetry, BoardShape shape = Board::DEFAULT_SHAPE, int boardXSize = -1, int boardYSize = -1);
  void copyOutputsWithSymmetry(const float* src, float* dst, int nSize, int hSize, int wSize, int symmetry, BoardShape shape = Board::DEFAULT_SHAPE, int boardXSize = -1, int boardYSize = -1);

  //Applies a symmetry to a location
  Loc getSymLoc(int x, int y, const Board& board, int symmetry);
  Loc getSymLoc(Loc loc, const Board& board, int symmetry);

  //Applies a symmetry to a board
  Board getSymBoard(const Board& board, int symmetry);

  //Get the symmetry equivalent to first applying firstSymmetry and then applying nextSymmetry.
  int compose(int firstSymmetry, int nextSymmetry, BoardShape shape = Board::DEFAULT_SHAPE);

  //Fill isSymDupLoc with true on all but one copy of each symmetrically equivalent move, and false everywhere else.
  //isSymDupLocs should be an array of size Board::MAX_ARR_SIZE
  //This implementation depends on the fixed order of the Y coordinate permutations.
  //Skip excluded root moves and preserve restrictions on both players' continuations.
  void markDuplicateMoveLocs(
    const Board& board,
    const BoardHistory& hist,
    const std::vector<int>& avoidMoves,
    const std::vector<int>& oppAvoidMoves,
    bool* isSymDupLoc,
    Loc* representative,
    std::vector<int>& validSymmetries
  );
}

#endif  // NEURALNET_NNINPUTS_H_
