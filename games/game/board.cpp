#include "../game/board.h"

/*
 * board.cpp
 * Originally from an unreleased project back in 2010, modified since.
 * Authors: brettharrison (original), David Wu (original and later modificationss).
 */

#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <vector>

#include "../core/rand.h"
#include "../game/benty.h"

using namespace std;

bool Board::isPlayablePoint(BoardShape shape, int x, int y, int xSize, int ySize) {
  if(x < 0 || y < 0 || x >= xSize || y >= ySize || !isValidSizeForShape(xSize,ySize,shape))
    return false;
  switch(shape) {
  case BoardShape::Hex:
    return true;
  case BoardShape::Y:
    return x + y < xSize;
  case BoardShape::Yavalath: {
    int radius = (xSize - 1) / 2;
    return radius <= x + y && x + y <= 3 * radius;
  }
  case BoardShape::BentY:
    return BentY::getTopology(xSize).playable[y * xSize + x];
  default:
    ASSERT_UNREACHABLE;
    return false;
  }
}

bool Board::isValidSizeForShape(int xSize, int ySize, BoardShape shape) {
  switch(shape) {
  case BoardShape::Hex:
    return true;
  case BoardShape::Y:
    return xSize == ySize;
  case BoardShape::Yavalath:
    return xSize == ySize && xSize > 0 && xSize % 2 == 1;
  case BoardShape::BentY:
    return xSize == ySize && BentY::isSupportedTensorLen(xSize);
  default:
    ASSERT_UNREACHABLE;
    return false;
  }
}

string BoardShapeIO::toString(BoardShape shape) {
  switch(shape) {
  case BoardShape::Hex:
    return "hex";
  case BoardShape::Y:
    return "y";
  case BoardShape::Yavalath:
    return "yavalath";
  case BoardShape::BentY:
    return "bentY";
  default:
    ASSERT_UNREACHABLE;
    return "";
  }
}

bool BoardShapeIO::tryParse(const string& s, BoardShape& shape) {
  for(BoardShape candidate : {BoardShape::Hex, BoardShape::Y, BoardShape::Yavalath, BoardShape::BentY}) {
    if(Global::isEqualCaseInsensitive(s,toString(candidate))) {
      shape = candidate;
      return true;
    }
  }
  return false;
}

BoardShape BoardShapeIO::parse(const string& s) {
  BoardShape shape;
  if(tryParse(s, shape))
    return shape;
  throw StringError("Could not parse board shape: " + s);
}

//STATIC VARS-----------------------------------------------------------------------------
bool Board::IS_ZOBRIST_INITALIZED = false;
Hash128 Board::ZOBRIST_SIZE_X_HASH[MAX_LEN+1];
Hash128 Board::ZOBRIST_SIZE_Y_HASH[MAX_LEN+1];
Hash128 Board::ZOBRIST_BOARD_SHAPE_HASH[4];
Hash128 Board::ZOBRIST_BOARD_HASH[MAX_ARR_SIZE][4];
Hash128 Board::ZOBRIST_PLAYER_HASH[4];
Hash128 Board::ZOBRIST_MOVENUM_HASH[MAX_ARR_SIZE];
Hash128 Board::ZOBRIST_LASTMOVE_HASH[MAX_ARR_SIZE];
const Hash128 Board::ZOBRIST_GAME_IS_OVER = //Based on sha256 hash of Board::ZOBRIST_GAME_IS_OVER
  Hash128(0xb6f9e465597a77eeULL, 0xf1d583d960a4ce7fULL);

//LOCATION--------------------------------------------------------------------------------
void Location::getAdjacentOffsets(short adj_offsets[8], int x_size)
{
  //first 6 are connections on the triangular hex grid
  adj_offsets[0] = -(x_size+1);
  adj_offsets[1] = -1;
  adj_offsets[2] = 1;
  adj_offsets[3] = (x_size+1);
  adj_offsets[4] = -(x_size + 1) + 1;
  adj_offsets[5] = (x_size + 1) - 1;
  adj_offsets[6] = - (x_size + 1) - 1;
  adj_offsets[7] = (x_size + 1) + 1;
}

//CONSTRUCTORS AND INITIALIZATION----------------------------------------------------------

Board::Board()
{
  init(DEFAULT_LEN,DEFAULT_LEN,DEFAULT_SHAPE);
}

Board::Board(int x, int y)
{
  init(x,y,DEFAULT_SHAPE);
}

Board::Board(int x, int y, BoardShape boardShape)
{
  init(x,y,boardShape);
}


void Board::init(int xS, int yS, BoardShape boardShape)
{
  assert(IS_ZOBRIST_INITALIZED);
  if(xS < 0 || yS < 0 || xS > MAX_LEN || yS > MAX_LEN)
    throw StringError("Board::init - invalid board size");
  if(!isValidSizeForShape(xS,yS,boardShape))
    throw StringError("Board::init - invalid board size for " + BoardShapeIO::toString(boardShape));

  x_size = xS;
  y_size = yS;
  shape = boardShape;

  for(int i = 0; i < MAX_ARR_SIZE; i++)
    colors[i] = C_WALL;

  movenum = 0;
  stonenum = 0;

  for(int y = 0; y < y_size; y++)
  {
    for(int x = 0; x < x_size; x++)
    {
      Loc loc = (x+1) + (y+1)*(x_size+1);
      if(isPlayablePoint(x,y))
        colors[loc] = C_EMPTY;
    }
  }

  pos_hash = ZOBRIST_SIZE_X_HASH[x_size] ^ ZOBRIST_SIZE_Y_HASH[y_size] ^ ZOBRIST_BOARD_SHAPE_HASH[(int)shape];

  Location::getAdjacentOffsets(adj_offsets,x_size);
}


void Board::initHash()
{
  if(IS_ZOBRIST_INITALIZED)
    return;
  Rand rand("Board::initHash()");

  auto nextHash = [&rand]() {
    uint64_t h0 = rand.nextUInt64();
    uint64_t h1 = rand.nextUInt64();
    return Hash128(h0,h1);
  };

  for(int i = 0; i<4; i++)
    ZOBRIST_PLAYER_HASH[i] = nextHash();

  //Keep player hashes independent of the compiled board size.
  for(int i = 0; i<MAX_ARR_SIZE; i++) {
    for(Color j = 0; j<4; j++) {
      if(j == C_EMPTY || j == C_WALL)
        ZOBRIST_BOARD_HASH[i][j] = Hash128();
      else
        ZOBRIST_BOARD_HASH[i][j] = nextHash();

    }
  }

  for(int i = 0; i < MAX_ARR_SIZE; i++) {
    ZOBRIST_MOVENUM_HASH[i] = nextHash();
    ZOBRIST_LASTMOVE_HASH[i] = nextHash();
  }
  ZOBRIST_MOVENUM_HASH[0] = Hash128();

  //Reseed the random number generator so that these size hashes are also
  //not affected by the size of the board we compile with
  rand.init("Board::initHash() for ZOBRIST_SIZE hashes");
  for(int i = 0; i<MAX_LEN+1; i++) {
    ZOBRIST_SIZE_X_HASH[i] = nextHash();
    ZOBRIST_SIZE_Y_HASH[i] = nextHash();
  }
  for(int i = 0; i<3; i++)
    ZOBRIST_BOARD_SHAPE_HASH[i] = nextHash();

  ZOBRIST_BOARD_SHAPE_HASH[(int)BoardShape::Hex] = Hash128();

  IS_ZOBRIST_INITALIZED = true;
}


bool Board::isOnBoard(Loc loc) const {
  return loc >= 0 && loc < MAX_ARR_SIZE && colors[loc] != C_WALL;
}

bool Board::isPlayablePoint(int x, int y) const {
  return isPlayablePoint(shape, x, y, x_size, y_size);
}

int Board::playableArea() const {
  assert(isValidSizeForShape(x_size,y_size,shape));
  switch(shape) {
  case BoardShape::Hex:
    return x_size * y_size;
  case BoardShape::Y:
    return x_size * (x_size + 1) / 2;
  case BoardShape::Yavalath: {
    int n = (x_size - 1) / 2;
    return x_size * y_size - n * (n + 1);
  }
  case BoardShape::BentY:
    return (int)BentY::getTopology(x_size).points.size();
  default:
    ASSERT_UNREACHABLE;
    return 0;
  }
}

int Board::sideMask(Loc loc) const {
  if(!isOnBoard(loc))
    return 0;
  int x = Location::getX(loc,x_size);
  int y = Location::getY(loc,x_size);
  switch(shape) {
  case BoardShape::Y: {
    int sidesTouched = 0;
    if(y == 0)
      sidesTouched |= 1;
    if(x == 0)
      sidesTouched |= 2;
    if(x + y == x_size - 1)
      sidesTouched |= 4;
    return sidesTouched;
  }
  case BoardShape::Hex:
  case BoardShape::Yavalath:
    return 0;
  case BoardShape::BentY:
    return BentY::getTopology(x_size).sideMasks[y * x_size + x];
  default:
    ASSERT_UNREACHABLE;
    return 0;
  }
}

int Board::getAdjacentLocs(Loc loc, Loc buf[6]) const {
  if(!isOnBoard(loc))
    return 0;
  if(shape == BoardShape::BentY) {
    int x = Location::getX(loc,x_size);
    int y = Location::getY(loc,x_size);
    int pos = y * x_size + x;
    const vector<int>& adjacent = BentY::getTopology(x_size).neighbors[pos];
    for(int i = 0; i < (int)adjacent.size(); i++) {
      int adjPos = adjacent[i];
      buf[i] = Location::getLoc(adjPos % x_size, adjPos / x_size, x_size);
    }
    return (int)adjacent.size();
  }
  for(int i = 0; i < 6; i++)
    buf[i] = loc + adj_offsets[i];
  return 6;
}

//Check if moving here is illegal.
bool Board::isLegal(Loc loc, Player pla) const
{
  if(pla != P_BLACK && pla != P_WHITE)
    return false;
  return loc == PASS_LOC || (
    loc >= 0 &&
    loc < MAX_ARR_SIZE &&
    (colors[loc] == C_EMPTY)
  );
}

bool Board::setStone(Loc loc, Color color)
{
  if(loc < 0 || loc >= MAX_ARR_SIZE || colors[loc] == C_WALL)
    return false;
  if(color != C_BLACK && color != C_WHITE && color != C_EMPTY)
    return false;

  Color colorOld = colors[loc];
  colors[loc] = color;
  pos_hash ^= ZOBRIST_BOARD_HASH[loc][colorOld];
  pos_hash ^= ZOBRIST_BOARD_HASH[loc][color];

  if(colorOld != C_EMPTY)
    stonenum--;
  if(color != C_EMPTY)
    stonenum++;

  return true;
}
bool Board::setStones(const std::vector<Move>& placements) {
  Board result(*this);
  bool seen[MAX_ARR_SIZE] = {};
  for(const Move& placement: placements) {
    if(!result.setStone(placement.loc,placement.pla) || seen[placement.loc])
      return false;
    seen[placement.loc] = true;
  }
  *this = result;
  return true;
}

// Passes can take a game beyond the precomputed move numbers.
static Hash128 moveNumberHash(unsigned int turn) {
  if(turn < Board::MAX_ARR_SIZE)
    return Board::ZOBRIST_MOVENUM_HASH[turn];
  return Hash128(Hash::murmurMix(turn),Hash::splitMix64(turn));
}

//Plays the specified move, assuming it is legal.
void Board::playMoveAssumeLegal(Loc loc, Player pla)
{
  pos_hash ^= moveNumberHash(movenum);
  movenum++;
  pos_hash ^= moveNumberHash(movenum);

  if(loc != PASS_LOC) {
    bool suc = setStone(loc,pla);
    assert(suc);
    (void)suc;
  }
}

// A non-pass move only places a stone on an empty point. Passes still count in the position hash.
void Board::undoMoveAssumeLegal(Loc loc) {
  assert(movenum > 0);
  pos_hash ^= moveNumberHash(movenum);
  movenum--;
  pos_hash ^= moveNumberHash(movenum);
  if(loc != PASS_LOC) {
    bool suc = setStone(loc,C_EMPTY);
    assert(suc);
    (void)suc;
  }
}

Hash128 Board::getSitHash(Player pla) const {
  Hash128 h = pos_hash;
  h ^= Board::ZOBRIST_PLAYER_HASH[pla];
  return h;
}


//TACTICAL STUFF--------------------------------------------------------------------


void Board::checkConsistency() const {
  const string errLabel = string("Board::checkConsistency(): ");


  int stones = 0;
  Hash128 tmp_pos_hash = ZOBRIST_SIZE_X_HASH[x_size] ^ ZOBRIST_SIZE_Y_HASH[y_size] ^ ZOBRIST_BOARD_SHAPE_HASH[(int)shape];
  for(Loc loc = 0; loc < MAX_ARR_SIZE; loc++) {
    int x = Location::getX(loc,x_size);
    int y = Location::getY(loc,x_size);
    if(!isPlayablePoint(x,y)) {
      if(colors[loc] != C_WALL)
        throw StringError(errLabel + "Non-WALL value outside of board legal area");
    }
    else {
      if(colors[loc] == C_BLACK || colors[loc] == C_WHITE) {
        stones++;
        tmp_pos_hash ^= ZOBRIST_BOARD_HASH[loc][colors[loc]];
        tmp_pos_hash ^= ZOBRIST_BOARD_HASH[loc][C_EMPTY];
      }
      else if(colors[loc] != C_EMPTY)
        throw StringError(errLabel + "Non-(black,white,empty) value within board legal area");
    }
  }

  tmp_pos_hash ^= moveNumberHash(movenum);

  if(pos_hash != tmp_pos_hash)
    throw StringError(errLabel + "Pos hash does not match expected");

  if(stonenum != stones)
    throw StringError(errLabel + "stoneNum does not match expected");


  short tmpAdjOffsets[8];
  Location::getAdjacentOffsets(tmpAdjOffsets,x_size);
  for(int i = 0; i<8; i++)
    if(tmpAdjOffsets[i] != adj_offsets[i])
      throw StringError(errLabel + "Corrupted adj_offsets array");
}

//IO FUNCS------------------------------------------------------------------------------------------

static void printShapedBoard(ostream&, const Board&, Loc, const vector<Move>*, bool);
#include "../../cpp/game/boardio.inc"

string Location::humanColumn(int x) {
  string s;
  int col = x + 1;
  while(col > 0) {
    col -= 1;
    s += (char)('a' + (col % 26));
    col /= 26;
  }
  std::reverse(s.begin(), s.end());
  return s;
}

static bool isHumanCoordLetter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool Location::tryParseHumanColumn(const string& s, size_t& pos, int& x) {
  size_t start = pos;
  int col = 0;
  while(pos < s.length() && isHumanCoordLetter(s[pos])) {
    char c = s[pos];
    if(c >= 'A' && c <= 'Z')
      c = (char)(c - 'A' + 'a');
    if(col > Board::MAX_LEN)
      return false;
    col = col * 26 + (c - 'a' + 1);
    pos++;
  }
  if(pos == start)
    return false;
  x = col - 1;
  return true;
}

static int printableColumnsInRow(const Board& board, int y) {
  return board.shape == BoardShape::Y ? board.x_size - y : board.x_size;
}

static bool rowLooksSpaced(const string& line, int columns) {
  if(columns <= 0 || line.length() != (size_t)(2 * columns - 1))
    return false;
  for(size_t i = 1; i < line.length(); i += 2)
    if(line[i] != ' ')
      return false;
  return true;
}

string Location::toString(Loc loc, const Board& b) {
  if(loc == Board::PASS_LOC || loc == Board::NULL_LOC)
    return toStringMach(loc,b);
  int x = getX(loc,b.x_size);
  int y = getY(loc,b.x_size);
  if(!b.isPlayablePoint(x,y))
    return toStringMach(loc,b);
  if(b.shape == BoardShape::Hex) {
    if(b.x_size > 25*5 || b.y_size > 25*5)
      return toStringMach(loc,b);
    return formatGtpPoint(2*x+y+1,2*(b.y_size-y));
  }
  return humanColumn(x) + std::to_string(y+1);
}

string Location::toStringMach(Loc loc, const Board& b) {
  if(loc == Board::PASS_LOC)
    return "pass";
  if(loc == Board::NULL_LOC)
    return "null";
  int x = getX(loc,b.x_size);
  int y = getY(loc,b.x_size);
  if(b.shape == BoardShape::Hex) {
    x = 2*x+y+1;
    y = 2*y+1;
  }
  char buf[128];
  snprintf(buf,sizeof(buf),"(%d,%d)",x,y);
  return string(buf);
}

bool Location::tryOfString(const string& str, const Board& b, Loc& result) {
  string s = Global::trim(str);
  if(s.length() < 2)
    return false;
  if(Global::isEqualCaseInsensitive(s,string("pass")) || Global::isEqualCaseInsensitive(s,string("pss"))) {
    result = Board::PASS_LOC;
    return true;
  }
  int x, y;
  if(s[0] == '(') {
    if(!tryParseMachinePoint(s,x,y))
      return false;
  }
  else if(b.shape == BoardShape::Hex) {
    if(!tryParseGtpPoint(s,x,y) || y < 1 || y > 2*b.y_size)
      return false;
    y = 2*b.y_size + 1 - y;
  }
  else {
    size_t pos = 0;
    if(!tryParseHumanColumn(s,pos,x) || !Global::tryStringToInt(s.substr(pos),y) || y < 1 || y > b.y_size)
      return false;
    y--;
  }

  if(b.shape == BoardShape::Hex) {
    // Undo the skew only within the printed board, before subtracting coordinates.
    if(y < 1 || y > 2*b.y_size || y % 2 == 0)
      return false;
    y = (y - 1) / 2;
    if(x <= y || x >= 2*b.x_size + y || (x - y) % 2 == 0)
      return false;
    x = (x - y - 1) / 2;
  }
  else if(!b.isPlayablePoint(x,y))
    return false;
  result = getLoc(x,y,b.x_size);
  return true;
}

Loc Location::ofString(const string& str, const Board& b) {
  Loc result;
  if(tryOfString(str,b,result))
    return result;
  throw StringError("Could not parse board location: " + str);
}


static void printShapedBoard(ostream& out, const Board& board, Loc markLoc, const vector<Move>* hist, bool showCoords) {
  if(showCoords) {
    if(Location::humanColumn(board.x_size-1).length() > 1) {
      out << "   ";
      for(int x = 0; x < board.x_size; x++) {
        string column = Location::humanColumn(x);
        out << (column.length() > 1 ? column[0] : ' ');
        if(x < board.x_size-1)
          out << ' ';
      }
      out << "\n";
    }
    out << "   ";
    for(int x = 0; x < board.x_size; x++) {
      string column = Location::humanColumn(x);
      out << column[column.length()-1];
      if(x < board.x_size-1)
        out << " ";
    }
    out << "\n";
  }

  for(int y = 0; y < board.y_size; y++)
  {
    if(showCoords) {
      char buf[16];
      snprintf(buf, sizeof(buf), "%2d", y+1);
      out << buf << ' ';
    }
    for(int i = 0; i < y; i++)
      out << ' ';

    int playableWidth = printableColumnsInRow(board,y);
    printBoardRow(out,board,markLoc,hist,y,playableWidth);
  }
  out << "\n";
}

Board Board::parseBoard(int xSize, int ySize, BoardShape shape, const string& s, char lineDelimiter) {
  Board board(xSize,ySize,shape);
  vector<string> lines = parseBoardRows(s,lineDelimiter,ySize);
  for(int y = 0; y<ySize; y++) {
    const string& line = lines[y];

    const int width = printableColumnsInRow(board,y);
    // A spaced triangular row can have the length of a compact rectangular row.
    const bool spaced = rowLooksSpaced(line,width) || rowLooksSpaced(line,xSize);
    const size_t columns = spaced ? (line.size()+1)/2 : line.size();
    if(columns != width && columns != xSize)
      throw StringError("Board::parseBoard - line length not compatible with xSize");

    for(int x = 0; x<columns; x++) {
      char c = line[spaced ? x*2 : x];
      Loc loc = Location::getLoc(x,y,board.x_size);
      if(board.colors[loc] == C_WALL) {
        if(c != '#')
          throw StringError(string("Board::parseBoard - non-wall character outside playable area near ") + Location::toStringMach(loc,board));
        continue;
      }
      if(c == '#') {
        throw StringError(string("Board::parseBoard - wall on playable point near ") + Location::toString(loc,board));
      }
      if(c == '.' || c == ' ' || c == '*' || c == ',' || c == '`')
        continue;
      if(c == 'o' || c == 'O')
        board.setStone(loc,P_WHITE);
      else if(c == 'x' || c == 'X')
        board.setStone(loc,P_BLACK);
      else
        throw StringError(string("Board::parseBoard - could not parse board character: ") + c);
    }
  }
  return board;
}
