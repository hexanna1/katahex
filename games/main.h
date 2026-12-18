#include "core/global.h"

namespace MainCmds {
  int analysis(const std::vector<std::string>& args);
  int batchrawnn(const std::vector<std::string>& args);
  int gtp(const std::vector<std::string>& args);
  int match(const std::vector<std::string>& args);
  int selfplay(const std::vector<std::string>& args);
}

namespace Version {
  std::string getKataGoVersion();
  std::string getKataGoVersionForHelp();
  std::string getKataGoVersionFullInfo();
  std::string getGitRevision();
}
