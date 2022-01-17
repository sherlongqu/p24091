#pragma once

#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <string>

namespace edgevision {

enum class LogLevel { kTrace = 0, kDebug, kInfo, kWarn, kError, kOff };

/// Process wide logger. Writes one line per record to stderr and optionally
/// mirrors it into a file, which is what the systemd unit relies on for
/// post-mortem inspection of long runs.
class Logger {
 public:
  static Logger& instance();

  void set_level(LogLevel level);
  LogLevel level() const { return level_; }

  /// Opens (or creates) a log file. Returns false when the path cannot be used.
  bool set_file(const std::string& path);
  void close_file();

  void log(LogLevel level, const char* file, int line, const char* fmt, ...);

 private:
  Logger() = default;

  static const char* level_name(LogLevel level);

  LogLevel level_ = LogLevel::kInfo;
  std::mutex mutex_;
  std::FILE* file_ = nullptr;
};

}  // namespace edgevision

#define EDGEVISION_LOG(level, ...) \
  ::edgevision::Logger::instance().log(level, __FILE__, __LINE__, __VA_ARGS__)

#define LOG_TRACE(...) EDGEVISION_LOG(::edgevision::LogLevel::kTrace, __VA_ARGS__)
#define LOG_DEBUG(...) EDGEVISION_LOG(::edgevision::LogLevel::kDebug, __VA_ARGS__)
#define LOG_INFO(...) EDGEVISION_LOG(::edgevision::LogLevel::kInfo, __VA_ARGS__)
#define LOG_WARN(...) EDGEVISION_LOG(::edgevision::LogLevel::kWarn, __VA_ARGS__)
#define LOG_ERROR(...) EDGEVISION_LOG(::edgevision::LogLevel::kError, __VA_ARGS__)
