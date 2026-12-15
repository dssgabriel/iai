// SPDX-License-Identifier: Apache-2.0
#ifndef INCLUDED_IAI_TESTS_CHECK_ASSERTION
#define INCLUDED_IAI_TESTS_CHECK_ASSERTION

#ifndef NDEBUG
#include <array>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <source_location>
#include <string>
#include <string_view>

#include <sys/wait.h>
#include <unistd.h>

#include <catch2/catch_test_macros.hpp>

// Keep the assertion in a child so Catch2 can report the termination and stderr separately.
template <class Operation>
auto check_assertion(
  Operation operation,
  std::string_view expected,
  std::string_view alternative = {},
  std::source_location caller  = std::source_location::current()
) -> void {
  const std::unique_ptr<std::FILE, decltype(&std::fclose)> output(std::tmpfile(), &std::fclose);
  REQUIRE(output != nullptr);
  const auto child = fork();
  if (child == 0) {
    std::signal(SIGABRT, SIG_DFL);
    alarm(5);
    if (dup2(fileno(output.get()), STDERR_FILENO) == -1) {
      std::_Exit(EXIT_FAILURE);
    }
    operation();
    std::_Exit(EXIT_SUCCESS);
  }

  REQUIRE(child > 0);
  int status{};
  auto result = waitpid(child, &status, 0);
  while (result == -1 && errno == EINTR) {
    result = waitpid(child, &status, 0);
  }
  REQUIRE(result == child);
  REQUIRE(std::fseek(output.get(), 0, SEEK_SET) == 0);
  std::string diagnostic;
  std::array<char, 512> line{};
  while (std::fgets(line.data(), line.size(), output.get()) != nullptr) {
    diagnostic += line.data();
  }

  INFO(caller.file_name() << ":" << caller.line() << " " << diagnostic);
  CAPTURE(expected, alternative, status);
  REQUIRE(WIFSIGNALED(status));
  CHECK(WTERMSIG(status) == SIGABRT);
  CHECK((diagnostic.contains(expected) || (!alternative.empty() && diagnostic.contains(alternative))));
}
#endif // NDEBUG

#endif // INCLUDED_IAI_TESTS_CHECK_ASSERTION
