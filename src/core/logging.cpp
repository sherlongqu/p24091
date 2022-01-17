#include "edgevision/core/logging.hpp"

#include <array>
#include <chrono>
#include <cstring>
#include <ctime>

namespace edgevision {
namespace {

std::string format_time() {
  using namespace std::chrono;
  const auto now = system_clock::now();
  const auto whole_seconds = time_point_cast<seconds>(now);
  const auto millis = duration_cast<milliseconds>(now - whole_seconds).count();

  std::time_t raw = system_clock::to_time_t(now);
  std::tm parts{};
  localtime_r(&raw, &parts);

  std::array<char, 32> date{};
  std::strftime(date.data(), date.size(), "%Y-%m-%d %H:%M:%S", &parts);

  std::array<char, 48> out{};
  std::snprintf(out.data(), out.size(), "%s.%03d", date.data(), static_cast<int>(millis));
  return std::string(out.data());
}

/// Strip the leading directories so log lines stay readable on a 80 column
/// serial console.
const char* short_name(const char* path) {
  const char* slash = std::strrchr(path, '/');
  return slash != nullptr ? slash + 1 : path;
}

}  // namespace

Logger& Logger::instance() {
  static Logger logger;
  return logger;
}

void Logger::set_level(LogLevel level) { level_ = level; }

bool Logger::set_file(const std::string& path) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (file_ != nullptr) {
    std::fclose(file_);
    file_ = nullptr;
  }
  file_ = std::fopen(path.c_str(), "a");
  return file_ != nullptr;
}

void Logger::close_file() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (file_ != nullptr) {
    std::fclose(file_);
    file_ = nullptr;
  }
}

const char* Logger::level_name(LogLevel level) {
  switch (level) {
    case LogLevel::kTrace:
      return "TRACE";
    case LogLevel::kDebug:
      return "DEBUG";
    case LogLevel::kInfo:
      return "INFO";
    case LogLevel::kWarn:
      return "WARN";
    case LogLevel::kError:
      return "ERROR";
    case LogLevel::kOff:
      return "OFF";
  }
  return "UNKNOWN";
}

void Logger::log(LogLevel level, const char* file, int line, const char* fmt, ...) {
  if (level < level_ || level_ == LogLevel::kOff) {
    return;
  }

  std::array<char, 1024> message{};
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(message.data(), message.size(), fmt, args);
  va_end(args);

  const std::string line_text = format_time() + " [" + level_name(level) + "] " + short_name(file) +
                                ":" + std::to_string(line) + " " + message.data() + "\n";

  std::lock_guard<std::mutex> lock(mutex_);
  std::fputs(line_text.c_str(), stderr);
  if (file_ != nullptr) {
    std::fputs(line_text.c_str(), file_);
    std::fflush(file_);
  }
}

}  // namespace edgevision
