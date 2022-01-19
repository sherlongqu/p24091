#pragma once

// Minimal assertion based test harness. The tests run on the host as well as on
// the Jetson, so pulling in GoogleTest would be a needless dependency.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace edgevision {
namespace test {

struct TestCase {
  std::string name;
  void (*function)();
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> tests;
  return tests;
}

inline int& failure_count() {
  static int failures = 0;
  return failures;
}

struct Registrar {
  Registrar(const std::string& name, void (*function)()) {
    registry().push_back({name, function});
  }
};

inline int run_all(const char* suite) {
  int failed = 0;
  for (const auto& test : registry()) {
    failure_count() = 0;
    std::printf("[ RUN      ] %s.%s\n", suite, test.name.c_str());
    test.function();
    if (failure_count() == 0) {
      std::printf("[       OK ] %s.%s\n", suite, test.name.c_str());
    } else {
      std::printf("[  FAILED  ] %s.%s (%d checks)\n", suite, test.name.c_str(),
                  failure_count());
      ++failed;
    }
  }
  std::printf("[==========] %zu tests, %d failed\n", registry().size(), failed);
  return failed == 0 ? 0 : 1;
}

}  // namespace test
}  // namespace edgevision

#define EV_TEST(suite, name)                                                       \
  static void suite##_##name##_impl();                                             \
  static ::edgevision::test::Registrar suite##_##name##_registrar(                 \
      #name, &suite##_##name##_impl);                                              \
  static void suite##_##name##_impl()

#define EV_CHECK(condition)                                                        \
  do {                                                                             \
    if (!(condition)) {                                                            \
      std::printf("  check failed at %s:%d: %s\n", __FILE__, __LINE__,             \
                  #condition);                                                     \
      ::edgevision::test::failure_count() += 1;                                    \
    }                                                                              \
  } while (0)

#define EV_CHECK_NEAR(actual, expected, tolerance)                                 \
  do {                                                                             \
    const double ev_actual = static_cast<double>(actual);                          \
    const double ev_expected = static_cast<double>(expected);                      \
    if (std::fabs(ev_actual - ev_expected) > (tolerance)) {                        \
      std::printf("  check failed at %s:%d: %s=%.6f, expected %.6f +/- %.6f\n",    \
                  __FILE__, __LINE__, #actual, ev_actual, ev_expected,             \
                  static_cast<double>(tolerance));                                 \
      ::edgevision::test::failure_count() += 1;                                    \
    }                                                                              \
  } while (0)
