#ifndef COMMAND_GAMECOMMAND_H_
#define COMMAND_GAMECOMMAND_H_

#include "../core/global.h"
#include <atomic>
#include <csignal>

// Match and selfplay each own their signal state.
namespace {
std::atomic<bool> sigReceived(false);
std::atomic<bool> shouldStop(false);

void installGameSignalHandlers() {
  if(!std::atomic_is_lock_free(&shouldStop) || !std::atomic_is_lock_free(&sigReceived))
    throw StringError("Game signal handling requires lock-free flags");
  auto signalHandler = [](int) {
    sigReceived.store(true);
    shouldStop.store(true);
  };
  std::signal(SIGINT, signalHandler);
  std::signal(SIGTERM, signalHandler);
}
}

#endif
