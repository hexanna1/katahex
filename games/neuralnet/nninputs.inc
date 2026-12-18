static const int Y_SYM_PERMS[6][3] = {
  {0, 1, 2},
  {1, 2, 0},
  {2, 0, 1},
  {1, 0, 2},
  {0, 2, 1},
  {2, 1, 0},
};

int SymmetryHelpers::numSymmetries(BoardShape shape) {
  return shape == BoardShape::Hex ? 2 : shape == BoardShape::Yavalath ? 12 : 6;
}

std::array<int,SymmetryHelpers::NUM_SYMMETRIES> SymmetryHelpers::sampleSymmetries(
  BoardShape shape, int numSamples, bool useCyclic, Rand& rand
) {
  std::array<int,NUM_SYMMETRIES> views{};
  int count = numSymmetries(shape);
  if(useCyclic && numSamples == 3 && (shape == BoardShape::Y || shape == BoardShape::Yavalath)) {
    // Permutations 1 and 2 rotate the three coordinates by one and two places.
    views[0] = rand.nextInt(0,count-1);
    views[1] = compose(views[0],1,shape);
    views[2] = compose(views[0],2,shape);
  }
  else {
    std::iota(views.begin(),views.end(),0);
    for(int i = 0; i<numSamples; i++)
      std::swap(views[i],views[rand.nextInt(i,count-1)]);
  }
  return views;
}

static void getYSymCoords(int x, int y, int size, int symmetry, int& sx, int& sy) {
  assert(symmetry >= 0 && symmetry < 6);
  assert(Board::isPlayablePoint(BoardShape::Y, x, y, size, size));

  int coords[3] = {x, y, size - 1 - x - y};
  sx = coords[Y_SYM_PERMS[symmetry][0]];
  sy = coords[Y_SYM_PERMS[symmetry][1]];
  assert(Board::isPlayablePoint(BoardShape::Y, sx, sy, size, size));
}

static void getYavalathSymCoords(int x, int y, int size, int symmetry, int& sx, int& sy) {
  assert(symmetry >= 0 && symmetry < SymmetryHelpers::NUM_SYMMETRIES);
  assert(Board::isPlayablePoint(BoardShape::Yavalath, x, y, size, size));

  int n = (size - 1) / 2;
  int q = x - n;
  int r = y - n;
  int coords[3] = {q, r, -q - r};
  int base = symmetry % 6;
  // The first three permutations are cyclic, the last three are reflections.
  int sign = (base < 3 ? 1 : -1) * (symmetry < 6 ? 1 : -1);
  sx = sign * coords[Y_SYM_PERMS[base][0]] + n;
  sy = sign * coords[Y_SYM_PERMS[base][1]] + n;
  assert(Board::isPlayablePoint(BoardShape::Yavalath, sx, sy, size, size));
}

static void getSymCoords(int x, int y, int xSize, int ySize, BoardShape shape, int symmetry, int& sx, int& sy) {
  (void)ySize;
  assert(xSize == ySize);
  assert(symmetry >= 0 && symmetry < SymmetryHelpers::numSymmetries(shape));
  switch(shape) {
  case BoardShape::Y:
    getYSymCoords(x, y, xSize, symmetry, sx, sy);
    return;
  case BoardShape::Yavalath:
    getYavalathSymCoords(x, y, xSize, symmetry, sx, sy);
    return;
  case BoardShape::BentY: {
    int symPos = BentY::getTopology(xSize).symPos[y * xSize + x][symmetry];
    sx = symPos % xSize;
    sy = symPos / xSize;
    return;
  }
  default:
    ASSERT_UNREACHABLE;
  }
}

static int getSymmetryForPerm(const int perm[3]) {
  for(int symmetry = 0; symmetry < 6; symmetry++) {
    if(
      Y_SYM_PERMS[symmetry][0] == perm[0] &&
      Y_SYM_PERMS[symmetry][1] == perm[1] &&
      Y_SYM_PERMS[symmetry][2] == perm[2]
    )
      return symmetry;
  }
  ASSERT_UNREACHABLE;
  return 0;
}

static void copyWithSymmetry(const float* src, float* dst, int nSize, int hSize, int wSize, int cSize, bool useNHWC, int symmetry, BoardShape shape, int boardXSize, int boardYSize, bool reverse) {
  if(shape == BoardShape::Hex) {
    //Hex's rotation and player transposition are commuting involutions.
    const bool transpose = SymmetryHelpers::isHexTranspose(symmetry) && hSize == wSize;
    const bool rotate = SymmetryHelpers::isHexRotation(symmetry);
    copyRectWithSymmetry(src,dst,nSize,hSize,wSize,cSize,useNHWC,transpose,rotate,rotate);
    return;
  }
  assert(symmetry >= 0 && symmetry < SymmetryHelpers::NUM_SYMMETRIES);
  if(boardXSize <= 0)
    boardXSize = wSize;
  if(boardYSize <= 0)
    boardYSize = hSize;
  assert(boardXSize <= wSize);
  assert(boardYSize <= hSize);
  assert(boardXSize == boardYSize);
  int totalLen = nSize * hSize * wSize * cSize;
  std::fill(dst, dst + totalLen, 0.0f);

  // A point has the same image for every batch row and channel.
  const int area = hSize * wSize;
  const int pointStride = useNHWC ? cSize : 1;
  const int channelStride = useNHWC ? 1 : area;
  for(int y = 0; y<boardYSize; y++) {
    for(int x = 0; x<boardXSize; x++) {
      if(!Board::isPlayablePoint(shape,x,y,boardXSize,boardYSize))
        continue;
      int sx, sy;
      getSymCoords(x,y,boardXSize,boardYSize,shape,symmetry,sx,sy);
      int from = (y * wSize + x) * pointStride;
      int to = (sy * wSize + sx) * pointStride;
      if(reverse)
        std::swap(from,to);
      for(int n = 0; n<nSize; n++) {
        int base = n * area * cSize;
        for(int c = 0; c<cSize; c++) {
          int offset = base + c * channelStride;
          dst[offset + to] = src[offset + from];
        }
      }
    }
  }
}

void SymmetryHelpers::copyInputsWithSymmetry(const float* src, float* dst, int nSize, int hSize, int wSize, int cSize, bool useNHWC, int symmetry, BoardShape shape, int boardXSize, int boardYSize) {
  copyWithSymmetry(src, dst, nSize, hSize, wSize, cSize, useNHWC, symmetry, shape, boardXSize, boardYSize, false);
}

void SymmetryHelpers::copyOutputsWithSymmetry(const float* src, float* dst, int nSize, int hSize, int wSize, int symmetry, BoardShape shape, int boardXSize, int boardYSize) {
  copyWithSymmetry(src, dst, nSize, hSize, wSize, 1, false, symmetry, shape, boardXSize, boardYSize, true);
}

int SymmetryHelpers::compose(int firstSymmetry, int nextSymmetry, BoardShape shape) {
  if(shape == BoardShape::Hex)
    return firstSymmetry ^ nextSymmetry;
  assert(firstSymmetry >= 0 && firstSymmetry < SymmetryHelpers::NUM_SYMMETRIES);
  assert(nextSymmetry >= 0 && nextSymmetry < SymmetryHelpers::NUM_SYMMETRIES);
  int composedPerm[3];
  for(int i = 0; i < 3; i++)
    composedPerm[i] = Y_SYM_PERMS[firstSymmetry % 6][Y_SYM_PERMS[nextSymmetry % 6][i]];
  return getSymmetryForPerm(composedPerm) + ((firstSymmetry >= 6) != (nextSymmetry >= 6) ? 6 : 0);
}

static Loc getHexSymLoc(int x, int y, int xSize, int ySize, int symmetry) {
  bool transpose = SymmetryHelpers::isHexTranspose(symmetry);
  if(SymmetryHelpers::isHexRotation(symmetry)) {
    x = xSize - x - 1;
    y = ySize - y - 1;
  }

  if(transpose)
    std::swap(x,y);
  return Location::getLoc(x,y,transpose ? ySize : xSize);
}

Loc SymmetryHelpers::getSymLoc(int x, int y, const Board& board, int symmetry) {
  int xSize = board.x_size;
  int ySize = board.y_size;
  BoardShape shape = board.shape;
  if(shape == BoardShape::Hex)
    return getHexSymLoc(x,y,xSize,ySize,symmetry);
  assert(xSize == ySize);
  if(!Board::isPlayablePoint(shape, x, y, xSize, ySize))
    return Location::getLoc(x, y, xSize);

  int sx;
  int sy;
  getSymCoords(x, y, xSize, ySize, shape, symmetry, sx, sy);
  return Location::getLoc(sx, sy, xSize);
}

Loc SymmetryHelpers::getSymLoc(Loc loc, const Board& board, int symmetry) {
  if(loc == Board::NULL_LOC || loc == Board::PASS_LOC)
    return loc;
  return getSymLoc(Location::getX(loc,board.x_size), Location::getY(loc,board.x_size), board, symmetry);
}

Board SymmetryHelpers::getSymBoard(const Board& board, int symmetry) {
  assert(board.shape == BoardShape::Hex || board.x_size == board.y_size);
  bool transpose = board.shape == BoardShape::Hex && isHexTranspose(symmetry);
  Board symBoard(
    transpose ? board.y_size : board.x_size,
    transpose ? board.x_size : board.y_size,
    board.shape
  );
  for(int y = 0; y<board.y_size; y++) {
    for(int x = 0; x<board.x_size; x++) {
      Loc loc = Location::getLoc(x,y,board.x_size);
      if(!board.isOnBoard(loc))
        continue;
      Color color = board.colors[loc];
      if(color != C_BLACK && color != C_WHITE)
        continue;
      Loc symLoc = getSymLoc(x, y, board, symmetry);
      bool suc = symBoard.setStone(symLoc,color);
      assert(suc);
      (void)suc;
    }
  }
  return symBoard;
}

//-------------------------------------------------------------------------------------------------------------

static void setRowBin(float* rowBin, int pos, int feature, float value, int posStride, int featureStride) {
  rowBin[pos * posStride + feature * featureStride] = value;
}

Hash128 NNInputs::getHash(
  const Board& board, const BoardHistory& hist, Player nextPlayer,
  const MiscNNInputParams& nnInputParams
) {
  Hash128 hash = hist.getGraphHash(board,nextPlayer);

  //Fold in asymmetric playout indicator
  if(nnInputParams.playoutDoublingAdvantage != 0) {
    int64_t playoutDoublingsDiscretized = (int64_t)(nnInputParams.playoutDoublingAdvantage*256.0f);
    hash.hash0 += Hash::splitMix64((uint64_t)playoutDoublingsDiscretized);
    hash.hash1 += Hash::basicLCong((uint64_t)playoutDoublingsDiscretized);
    hash ^= MiscNNInputParams::ZOBRIST_PLAYOUT_DOUBLINGS;
  }

  //Fold in policy temperature
  if(nnInputParams.nnPolicyTemperature != 1.0f) {
    int64_t nnPolicyTemperatureDiscretized = (int64_t)(nnInputParams.nnPolicyTemperature*2048.0f);
    hash.hash0 ^= Hash::basicLCong2((uint64_t)nnPolicyTemperatureDiscretized);
    hash.hash1 = Hash::splitMix64(hash.hash1 + (uint64_t)nnPolicyTemperatureDiscretized);
    hash.hash0 += hash.hash1;
    hash ^= MiscNNInputParams::ZOBRIST_NN_POLICY_TEMP;
  }

  // Fold in policyLocalFocus
  if(nnInputParams.policyLocalFocusPow != 0) {
    int64_t policyLocalFocusPowDiscretized = (int64_t)(nnInputParams.policyLocalFocusPow * 2048.0f);
    hash.hash0 ^= Hash::basicLCong2(hash.hash1 + (uint64_t)policyLocalFocusPowDiscretized);
    hash.hash1 = Hash::splitMix64(hash.hash0 + (uint64_t)policyLocalFocusPowDiscretized);
    hash.hash0 += hash.hash1;

    int64_t policyLocalFocusDistDiscretized = (int64_t)(nnInputParams.policyLocalFocusDist * 2048.0f);
    hash.hash0 ^= Hash::basicLCong2(hash.hash1 + (uint64_t)policyLocalFocusDistDiscretized);
    hash.hash1 = Hash::splitMix64(hash.hash0 + (uint64_t)policyLocalFocusDistDiscretized);
    hash.hash0 += hash.hash1;
  }

  return hash;
}

//===========================================================================================

void NNInputs::fillRow(
  const Board& board, const BoardHistory& hist, Player nextPlayer,
  const MiscNNInputParams& nnInputParams,
  int nnXLen, int nnYLen, bool useNHWC, float* rowBin, float* rowGlobal
) {
  assert(nnXLen <= NNPos::MAX_BOARD_LEN);
  assert(nnYLen <= NNPos::MAX_BOARD_LEN);
  assert(board.x_size <= nnXLen);
  assert(board.y_size <= nnYLen);
  std::fill(rowBin,rowBin+NativeTensor::NUM_SPATIAL_FEATURES*nnXLen*nnYLen,0.0f);
  std::fill(rowGlobal,rowGlobal+NativeTensor::NUM_GLOBAL_FEATURES,0.0f);

  Player pla = nextPlayer;
  Player opp = getOpp(pla);
  int xSize = board.x_size;
  int ySize = board.y_size;

  int featureStride;
  int posStride;
  if(useNHWC) {
    featureStride = 1;
    posStride = NativeTensor::NUM_SPATIAL_FEATURES;
  }
  else {
    featureStride = nnXLen * nnYLen;
    posStride = 1;
  }

  vector<int> plaComponent;
  vector<int> oppComponent;
  vector<int> plaComponentSides;
  vector<int> oppComponentSides;
  auto buildComponents = [&](Player componentPla, vector<int>& componentIds, vector<int>& componentSides) {
    componentIds.assign(Board::MAX_ARR_SIZE, -1);
    vector<Loc> stack;
    for(int boardY = 0; boardY < ySize; boardY++) {
      for(int boardX = 0; boardX < xSize; boardX++) {
        Loc start = Location::getLoc(boardX, boardY, xSize);
        if(board.colors[start] != componentPla || componentIds[start] >= 0)
          continue;
        int component = (int)componentSides.size();
        int sides = 0;
        componentIds[start] = component;
        stack.push_back(start);
        while(!stack.empty()) {
          Loc current = stack.back();
          stack.pop_back();
          sides |= board.sideMask(current);
          Loc adjacent[6];
          int numAdjacent = board.getAdjacentLocs(current, adjacent);
          for(int i = 0; i < numAdjacent; i++) {
            Loc next = adjacent[i];
            if(board.colors[next] == componentPla && componentIds[next] < 0) {
              componentIds[next] = component;
              stack.push_back(next);
            }
          }
        }
        componentSides.push_back(sides);
      }
    }
  };
  if(board.shape == BoardShape::BentY) {
    buildComponents(pla, plaComponent, plaComponentSides);
    buildComponents(opp, oppComponent, oppComponentSides);
  }

  for(int y = 0; y<ySize; y++) {
    for(int x = 0; x<xSize; x++) {
      int pos = NNPos::xyToPos(x,y,nnXLen);
      Loc loc = Location::getLoc(x,y,xSize);
      if(!board.isOnBoard(loc))
        continue;

      //Feature 0 - on board
      setRowBin(rowBin,pos,0, 1.0f, posStride, featureStride);

      Color stone = board.colors[loc];

      //Features 1,2 - pla,opp stone
      if(stone == pla)
        setRowBin(rowBin,pos,1, 1.0f, posStride, featureStride);
      else if(stone == opp)
        setRowBin(rowBin,pos,2, 1.0f, posStride, featureStride);

      if(board.shape == BoardShape::BentY) {
        Loc adjacent[6];
        int numAdjacent = board.getAdjacentLocs(loc, adjacent);
        // Expose graph-local structure that planar convolutions cannot see across the cut seams.
        if(numAdjacent == 5)
          setRowBin(rowBin, pos, 4, 1.0f, posStride, featureStride);
        if(stone == C_EMPTY) {
          int plaNeighbors = 0;
          int oppNeighbors = 0;
          int plaSides = board.sideMask(loc);
          int oppSides = plaSides;
          for(int i = 0; i < numAdjacent; i++) {
            Loc next = adjacent[i];
            if(board.colors[next] == pla) {
              plaNeighbors++;
              plaSides |= plaComponentSides[plaComponent[next]];
            }
            else if(board.colors[next] == opp) {
              oppNeighbors++;
              oppSides |= oppComponentSides[oppComponent[next]];
            }
          }
          auto atLeastTwoSides = [](int sides) {
            return (sides & (sides - 1)) != 0;
          };
          if(plaNeighbors >= 1) setRowBin(rowBin, pos, 5, 1.0f, posStride, featureStride);
          if(plaNeighbors >= 2) setRowBin(rowBin, pos, 6, 1.0f, posStride, featureStride);
          if(oppNeighbors >= 1) setRowBin(rowBin, pos, 7, 1.0f, posStride, featureStride);
          if(oppNeighbors >= 2) setRowBin(rowBin, pos, 8, 1.0f, posStride, featureStride);
          if(atLeastTwoSides(plaSides)) setRowBin(rowBin, pos, 9, 1.0f, posStride, featureStride);
          if(atLeastTwoSides(oppSides)) setRowBin(rowBin, pos, 10, 1.0f, posStride, featureStride);
          if(plaSides == 7) setRowBin(rowBin, pos, 11, 1.0f, posStride, featureStride);
          if(oppSides == 7) setRowBin(rowBin, pos, 12, 1.0f, posStride, featureStride);
        }
      }

    }
  }

  //policyLocalFocus
  if(
    nnInputParams.policyLocalFocusPow > 0 && hist.moveHistory.size() >= 1 &&
    board.isOnBoard(hist.moveHistory[hist.moveHistory.size() - 1].loc)) {
    Loc lastMove = hist.moveHistory[hist.moveHistory.size() - 1].loc;

    int pos = NNPos::locToPos(lastMove, board.x_size, nnXLen, nnYLen);
    setRowBin(rowBin, pos, 3, 1.0f, posStride, featureStride);
    rowGlobal[1] = 1.0;
    rowGlobal[2] = nnInputParams.policyLocalFocusPow * 3.0;
    rowGlobal[3] = 3.0 / nnInputParams.policyLocalFocusDist;
  }

  rowGlobal[0] = nextPlayer == C_WHITE ? 1.0 : 0.0;

  // Parameter 15 is used because there's actually a discontinuity in how training behavior works when this is
  // nonzero, no matter how slightly.
  if(nnInputParams.playoutDoublingAdvantage != 0) {
    rowGlobal[15] = 1.0;
    rowGlobal[16] = (float)(0.5 * nnInputParams.playoutDoublingAdvantage);
  }
}
