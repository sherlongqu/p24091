#include "edgevision/app/command_line.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>

namespace edgevision {
namespace {

bool parse_bool_text(const std::string& text, bool* value) {
  std::string lower = text;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (lower == "1" || lower == "true" || lower == "yes" || lower == "on") {
    *value = true;
    return true;
  }
  if (lower == "0" || lower == "false" || lower == "no" || lower == "off") {
    *value = false;
    return true;
  }
  return false;
}

}  // namespace

CommandLine::CommandLine(int argc, char** argv, const std::string& usage) : usage_(usage) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg.rfind("--", 0) != 0) {
      positional_.push_back(arg);
      continue;
    }

    const std::size_t equals = arg.find('=');
    if (equals != std::string::npos) {
      values_[arg.substr(2, equals - 2)] = arg.substr(equals + 1);
      continue;
    }

    const std::string key = arg.substr(2);
    // A following token that starts with '-' is another flag, not a value.
    if (i + 1 < argc && argv[i + 1][0] != '-') {
      values_[key] = argv[i + 1];
      ++i;
    } else {
      values_[key] = "true";
    }
  }
}

std::string CommandLine::get(const std::string& key, const std::string& fallback) const {
  const auto it = values_.find(key);
  return it != values_.end() ? it->second : fallback;
}

int CommandLine::get_int(const std::string& key, int fallback) const {
  const auto it = values_.find(key);
  if (it == values_.end()) {
    return fallback;
  }
  return static_cast<int>(std::strtol(it->second.c_str(), nullptr, 10));
}

double CommandLine::get_double(const std::string& key, double fallback) const {
  const auto it = values_.find(key);
  if (it == values_.end()) {
    return fallback;
  }
  return std::strtod(it->second.c_str(), nullptr);
}

bool CommandLine::get_bool(const std::string& key, bool fallback) const {
  const auto it = values_.find(key);
  if (it == values_.end()) {
    return fallback;
  }
  bool value = fallback;
  if (!parse_bool_text(it->second, &value)) {
    return fallback;
  }
  return value;
}

bool CommandLine::validate(std::string* /*error*/) const {
  if (has("help") || has("h")) {
    std::printf("%s", usage_.c_str());
    return false;
  }
  return true;
}

std::string CommandLine::first_unknown(const std::vector<std::string>& known) const {
  const std::set<std::string> accepted(known.begin(), known.end());
  for (const auto& entry : values_) {
    if (accepted.count(entry.first) == 0) {
      return entry.first;
    }
  }
  return {};
}

}  // namespace edgevision
