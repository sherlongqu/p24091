#pragma once

#include <map>
#include <string>
#include <vector>

namespace edgevision {

/// Tiny command line parser for the `--key value` / `--key=value` style used by
/// every binary in this project. Boolean flags may be passed alone.
///
/// The parser deliberately does not know about the configuration schema: main()
/// applies the overrides to the Config struct, which keeps the precedence rule
/// ("command line beats file") in one readable place.
class CommandLine {
 public:
  CommandLine(int argc, char** argv, const std::string& usage);

  bool has(const std::string& key) const { return values_.count(key) > 0; }

  std::string get(const std::string& key, const std::string& fallback = "") const;

  int get_int(const std::string& key, int fallback) const;
  double get_double(const std::string& key, double fallback) const;
  bool get_bool(const std::string& key, bool fallback) const;

  /// Prints usage and returns false when --help was requested.
  bool validate(std::string* error) const;

  /// Returns the first key that is not in `known`, or an empty string. Used by
  /// main() to reject typos such as --scor-threshold instead of ignoring them.
  std::string first_unknown(const std::vector<std::string>& known) const;

  const std::vector<std::string>& positional() const { return positional_; }

 private:
  std::string usage_;
  std::map<std::string, std::string> values_;
  std::vector<std::string> positional_;
};

}  // namespace edgevision
