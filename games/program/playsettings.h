#ifndef PROGRAM_PLAYSETTINGS_H_
#define PROGRAM_PLAYSETTINGS_H_

#include "../core/config_parser.h"

struct PlaySettings {
  //Play a bunch of mostly policy-distributed moves at the start to initialize a game.
  bool initGamesWithPolicy = false;
  double policyInitAvgMoveNum = 0.0;           // Avg number of moves
  double startPosesPolicyInitAvgMoveNum = 0.0; //Avg number of moves when using a starting position from sgf
  //Occasionally try some alternative moves and search the responses to them.
  double sidePositionProb = 0.0;

  //Temperature for moves sampled during policy initialization
  double policyInitAreaTemperature = 1.0;

  //With this probability, use only this many visits for a move, and record it with only this weight
  double cheapSearchProb = 0;
  int cheapSearchVisits = 0;
  float cheapSearchTargetWeight = 0.0f;
  double selfplayVisitScale = 0.0; //Positive values scale the visit caps by board width.

  //Attenuate the number of visits used in positions where one player or the other is extremely winning
  bool reduceVisits = false;
  double reduceVisitsThreshold = 100.0; //When mcts value is more extreme than this
  int reduceVisitsThresholdLookback = 1; //Value must be more extreme over the last this many turns
  int reducedVisitsMin = 0; //Number of visits at the most extreme winrate
  float reducedVisitsWeight = 1.0f; //Amount of weight to put on the training sample at minimum visits winrate.

  //Probabilistically favor samples that had high policy surprise (kl divergence).
  double policySurpriseDataWeight = 0.0;
  //Probabilistically favor samples that had high winLossValue surprise (kl divergence).
  double valueSurpriseDataWeight = 0.0;
  //Scale frequency weights for writing data by this
  double scaleDataWeight = 1.0;

  //Resign conditions
  bool allowResignation = false;
  double selfplayResignProb = 0.0;
  double resignThreshold = 0.0; //Require that mcts win value is less than this
  int resignConsecTurns = 1; //Require that both players have agreed on it continuously for this many turns

  // Early end game if draw rate very high
  bool allowEarlyDraw = false;
  double earlyDrawThreshold = 0.99;    // Require that mcts draw value is more than this
  int earlyDrawConsecTurns = 4;  // Require that both players have agreed on it continuously for this many turns
  double earlyDrawProbSelfplay = 0.9;

  //special openings
  double completelyRandomOpeningProb = 0.1;
  double completelyRandomOpeningFillRateAvg = 0.01; // Mean fill rate over playable cells
  double specialOpeningProb = 0.02;

  //Enable full data recording and a variety of other minor tweaks applying only for self-play training.
  bool forSelfPlay = false;

  //Asymmetric playouts training
  double normalAsymmetricPlayoutProb = 0.0; //Probability of asymmetric playouts on normal games
  double maxAsymmetricRatio = 2.0;

  //Record time taken per move
  bool recordTimePerMove = false;

  //Match visit temperature, decayed once per pair of played moves.
  double matchVisitsTemp = -1.0;
  double matchVisitsTempDecay = 0.5;

  static PlaySettings loadForMatch(ConfigParser& cfg);
  static PlaySettings loadForSelfplay(ConfigParser& cfg);
};

#endif // PROGRAM_PLAYSETTINGS_H_
