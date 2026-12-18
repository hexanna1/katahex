#include "../search/analysisdata.h"

AnalysisData::AnalysisData()
  :move(Board::NULL_LOC),
   numVisits(0),
   childVisits(0),
   childWeightSum(0.0),
   playSelectionValue(0.0),
   lcb(0.0),
   radius(0.0),
   utility(0.0),
   resultUtility(0.0),
   winLossValue(0.0),
   noResultValue(0.0),
   policyPrior(0.0),
   ess(0.0),
   weightFactor(0.0),
   weightSum(0.0),
   weightSqSum(0.0),
   utilitySqAvg(0.0),
   order(0),
   isSymmetryOf(Board::NULL_LOC),
   symmetry(0),
   pv(),
   pvVisits(),
   pvEdgeVisits(),
   node(NULL)
{}

bool operator<(const AnalysisData& a0, const AnalysisData& a1) {
  // Sort all 0-visit moves to the end.
  if(a0.numVisits > 0 && a1.numVisits == 0)
    return true;
  if(a1.numVisits > 0 && a0.numVisits == 0)
    return false;
  // Then sort by play selection value, the normal value for chosing moves to play.
  if(a0.playSelectionValue > a1.playSelectionValue)
    return true;
  if(a0.playSelectionValue < a1.playSelectionValue)
    return false;
  // Then by visits
  if(a0.numVisits > a1.numVisits)
    return true;
  if(a0.numVisits < a1.numVisits)
    return false;
  // Report focused moves ahead of unsearched policy suggestions.
  if((a0.childVisits > 0) != (a1.childVisits > 0))
    return a0.childVisits > 0;
  // Then just by raw policy
  else
    return a0.policyPrior > a1.policyPrior;
}

void AnalysisData::writePV(std::ostream& out, const Board& board) const {
  for(int j = 0; j<pv.size(); j++) {
    if(j > 0)
      out << " ";
    out << Location::toString(pv[j],board);
  }
}

void AnalysisData::writePVVisits(std::ostream& out) const {
  for(int j = 0; j<pvVisits.size(); j++) {
    if(j > 0)
      out << " ";
    out << pvVisits[j];
  }
}
void AnalysisData::writePVEdgeVisits(std::ostream& out) const {
  for(int j = 0; j<pvEdgeVisits.size(); j++) {
    if(j > 0)
      out << " ";
    out << pvEdgeVisits[j];
  }
}
