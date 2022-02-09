add_executable(unit_tests unit/core_tests.cpp)
target_link_libraries(unit_tests PRIVATE edgevision_core)
target_include_directories(unit_tests PRIVATE ${CMAKE_SOURCE_DIR})

add_test(NAME core_tests COMMAND unit_tests)
