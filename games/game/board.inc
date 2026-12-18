enum class BoardShape : int8_t {
  Y = 0,
  BentY = 1,
  Yavalath = 2,
  Hex = 3,
};

namespace BoardShapeIO {
  std::string toString(BoardShape shape);
  bool tryParse(const std::string& s, BoardShape& shape);
  BoardShape parse(const std::string& s);
}

struct Board
{
  //Initialization------------------------------
  //Initialize the zobrist hash.
  //MUST BE CALLED AT PROGRAM START!
  static void initHash();

  //Board parameters and Constants----------------------------------------

#ifdef DEFAULT_GAME_HEX
  static constexpr BoardShape DEFAULT_SHAPE = BoardShape::Hex;
#else
  static constexpr BoardShape DEFAULT_SHAPE = BoardShape::Y;
#endif

  static constexpr int MAX_LEN = COMPILE_MAX_BOARD_LEN;  //Maximum edge length allowed for the board
  static constexpr int DEFAULT_LEN = std::min(MAX_LEN,19); //Default edge length for board if unspecified
  static constexpr int MAX_ARR_SIZE = (MAX_LEN+1)*(MAX_LEN+2)+1; //Maximum size of arrays needed

  //Location used to indicate an invalid spot on the board.
  static constexpr Loc NULL_LOC = 0;
  //Location used to indicate a pass move is desired.
  static constexpr Loc PASS_LOC = 1;

  //Zobrist Hashing------------------------------
  static bool IS_ZOBRIST_INITALIZED;
  static Hash128 ZOBRIST_SIZE_X_HASH[MAX_LEN+1];
  static Hash128 ZOBRIST_SIZE_Y_HASH[MAX_LEN+1];
  static Hash128 ZOBRIST_BOARD_SHAPE_HASH[4];
  static Hash128 ZOBRIST_BOARD_HASH[MAX_ARR_SIZE][4];
  static Hash128 ZOBRIST_MOVENUM_HASH[MAX_ARR_SIZE];
  static Hash128 ZOBRIST_LASTMOVE_HASH[MAX_ARR_SIZE];
  static Hash128 ZOBRIST_PLAYER_HASH[4];
  static const Hash128 ZOBRIST_GAME_IS_OVER;

  //Constructors---------------------------------
  Board();  //Create Board of size (DEFAULT_LEN,DEFAULT_LEN)
  Board(int x, int y); //Create Board of size (x,y)
  Board(int x, int y, BoardShape shape); //Create Board of size (x,y) with the given shape
  //Functions------------------------------------

  bool isLegal(Loc loc, Player pla) const;
  //Check if this location is on the board
  bool isOnBoard(Loc loc) const;
  static bool isPlayablePoint(BoardShape shape, int x, int y, int xSize, int ySize);
  bool isPlayablePoint(int x, int y) const;
  int playableArea() const;
  int sideMask(Loc loc) const;
  int getAdjacentLocs(Loc loc, Loc buf[6]) const;
  static bool isValidSizeForShape(int xSize, int ySize, BoardShape shape);
  //Is this board empty?
  bool isEmpty() const { return stonenum == 0; }
  //Count the number of stones on the board
  int numStonesOnBoard() const { return stonenum; }
  bool isDeadOrCaptured(Loc loc) const;
  bool checkConnection(Player pla) const;

  //Sets the specified stone if possible, including overwriting existing stones.
  //Returns false if location or color were out of range.
  bool setStone(Loc loc, Color color);

  //Sets multiple stones. Returns false for invalid locations, colors, or duplicate locations.
  bool setStones(const std::vector<Move>& placements);

  //Plays the specified move, assuming it is legal.
  void playMoveAssumeLegal(Loc loc, Player pla);
  void undoMoveAssumeLegal(Loc loc);


  Hash128 getSitHash(Player pla) const;


  //Run some basic sanity checks on the board state, throws an exception if not consistent, for testing/debugging
  void checkConsistency() const;

  static Board parseBoard(int xSize, int ySize, BoardShape shape, const std::string& s, char lineDelimiter);
  static void printBoard(std::ostream& out, const Board& board, Loc markLoc, const std::vector<Move>* hist);
  //Data--------------------------------------------

  int x_size;                  //Horizontal size of board
  int y_size;                  //Vertical size of board
  BoardShape shape;            //Playable board geometry
  Color colors[MAX_ARR_SIZE];  //Color of each location on the board.
  int movenum; //how many moves
  int stonenum; //how many stones on board

  Hash128 pos_hash; //A zobrist hash of the current board position (does not include player to move)

  short adj_offsets[8]; //Indices 0-5: Offsets to add for adjacent triangular-hex points. 2 and 3 are +x and +y.

  private:
  bool checkHexConnection(int8_t* buf, Player pla) const;
  bool isHexDeadOrCaptured(Loc loc) const;
  void init(int xS, int yS, BoardShape boardShape);

  friend std::ostream& operator<<(std::ostream& out, const Board& board);
};
