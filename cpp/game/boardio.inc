char PlayerIO::colorToChar(Color c)
{
  switch(c) {
  case C_BLACK: return 'X';
  case C_WHITE: return 'O';
  case C_EMPTY: return '.';
  default:  return '#';
  }
}

string PlayerIO::playerToString(Color c)
{
  switch(c) {
  case C_BLACK: return "Black";
  case C_WHITE: return "White";
  case C_EMPTY: return "Empty";
  default:  return "Wall";
  }
}

string PlayerIO::playerToStringShort(Color c)
{
  switch(c) {
  case C_BLACK: return "B";
  case C_WHITE: return "W";
  case C_EMPTY: return "E";
  default:  return "";
  }
}

bool PlayerIO::tryParsePlayer(const string& s, Player& pla) {
  string str = Global::toLower(s);
  if(str == "black" || str == "b") {
    pla = P_BLACK;
    return true;
  }
  else if(str == "white" || str == "w") {
    pla = P_WHITE;
    return true;
  }
  return false;
}

Player PlayerIO::parsePlayer(const string& s) {
  Player pla = C_EMPTY;
  bool suc = tryParsePlayer(s,pla);
  if(!suc)
    throw StringError("Could not parse player: " + s);
  return pla;
}

static bool tryParseLetterCoordinate(char c, int& x) {
  if(c >= 'A' && c <= 'H')
    x = c-'A';
  else if(c >= 'a' && c <= 'h')
    x = c-'a';
  else if(c >= 'J' && c <= 'Z')
    x = c-'A'-1;
  else if(c >= 'j' && c <= 'z')
    x = c-'a'-1;
  else
    return false;
  return true;
}

// Machine coordinates are interpreted in the board's own coordinate system.
static bool tryParseMachinePoint(const string& s, int& x, int& y) {
  if(s.back() != ')')
    return false;
  vector<string> pieces = Global::split(s.substr(1,s.length()-2),',');
  return pieces.size() == 2 && Global::tryStringToInt(pieces[0],x) && Global::tryStringToInt(pieces[1],y);
}

// GTP columns skip I and use a second letter beyond Z.
static string formatGtpPoint(int x, int row) {
  const char* xChar = "ABCDEFGHJKLMNOPQRSTUVWXYZ";
  char buf[128];
  if(x <= 24)
    sprintf(buf,"%c%d",xChar[x],row);
  else
    sprintf(buf,"%c%c%d",xChar[x/25-1],xChar[x%25],row);
  return string(buf);
}

static bool tryParseGtpPoint(const string& s, int& x, int& y) {
  if(!tryParseLetterCoordinate(s[0],x))
    return false;
  size_t pos = 1;
  if((s[1] >= 'A' && s[1] <= 'Z') || (s[1] >= 'a' && s[1] <= 'z')) {
    int x1;
    if(!tryParseLetterCoordinate(s[1],x1))
      return false;
    x = (x+1) * 25 + x1;
    pos++;
  }
  return Global::tryStringToInt(s.substr(pos),y);
}

static vector<string> parseBoardRows(const string& s, char lineDelimiter, int ySize) {
  vector<string> lines = Global::split(Global::trim(s),lineDelimiter);

  //Throw away coordinate labels line if it exists
#ifdef KATAHEX
  if(lines.size() == ySize+1 && Global::isPrefix(Global::toLower(Global::trim(lines[0])),"a"))
#else
  if(lines.size() == ySize+1 && Global::isPrefix(lines[0],"A"))
#endif
    lines.erase(lines.begin());

  if(lines.size() != ySize)
    throw StringError("Board::parseBoard - string has different number of board rows than ySize");

  for(string& line: lines) {
    line = Global::trim(line);
    //Throw away coordinates if they exist
    size_t firstNonDigitIdx = 0;
    while(firstNonDigitIdx < line.length() && Global::isDigit(line[firstNonDigitIdx]))
      firstNonDigitIdx++;
    line.erase(0,firstNonDigitIdx);
    line = Global::trim(line);
  }
  return lines;
}

vector<Loc> Location::parseSequence(const string& str, const Board& board) {
  vector<string> pieces = Global::split(Global::trim(str),' ');
  vector<Loc> locs;
  for(size_t i = 0; i<pieces.size(); i++) {
    string piece = Global::trim(pieces[i]);
    if(piece.length() <= 0)
      continue;
    locs.push_back(Location::ofString(piece,board));
  }
  return locs;
}

static void printBoardRow(ostream& out, const Board& board, Loc markLoc, const vector<Move>* hist, int y, int width) {
  for(int x = 0; x < width; x++)
  {
    Loc loc = Location::getLoc(x,y,board.x_size);
    char s = PlayerIO::colorToChar(board.colors[loc]);
    if(board.colors[loc] == C_EMPTY && markLoc == loc)
      out << '@';
    else
      out << s;

    bool histMarked = false;
    if(hist != NULL) {
      size_t start = hist->size() >= 3 ? hist->size()-3 : 0;
      for(size_t i = 0; start+i < hist->size(); i++) {
        if((*hist)[start+i].loc == loc) {
          out << (1+i);
          histMarked = true;
          break;
        }
      }
    }

    if(x < width-1 && !histMarked)
      out << ' ';
  }
  out << "\n";
}

void Board::printBoard(ostream& out, const Board& board, Loc markLoc, const vector<Move>* hist) {
  if(hist != NULL)
    out << "MoveNum: " << hist->size() << " ";
  out << "HASH: " << board.pos_hash << "\n";
  bool showCoords = board.x_size <= 50 && board.y_size <= 50;
#ifdef KATAHEX
  if(board.shape != BoardShape::Hex) {
    printShapedBoard(out,board,markLoc,hist,showCoords);
    return;
  }
#endif
  if(showCoords) {
    const char* xChar = "ABCDEFGHJKLMNOPQRSTUVWXYZ";
    out << "  ";
    for(int x = 0; x < board.x_size; x++) {
      if(x <= 24) {
        out << " ";
        out << xChar[x];
      }
      else {
        out << "A" << xChar[x-25];
      }
    }
    out << "\n";
  }

  for(int y = 0; y < board.y_size; y++)
  {
    if(showCoords) {
      char buf[16];
      snprintf(buf,sizeof(buf),"%2d",board.y_size-y);
      out << buf << ' ';
    }
    printBoardRow(out,board,markLoc,hist,y,board.x_size);
  }
  out << "\n";
}

ostream& operator<<(ostream& out, const Board& board) {
  Board::printBoard(out,board,Board::NULL_LOC,NULL);
  return out;
}
