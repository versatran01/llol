# Injected with -DCMAKE_PROJECT_llol_INCLUDE: the upstream unit tests (cc_test)
# link benchmark::benchmark, but find_package(benchmark) is only called when
# BUILD_BENCHMARK=ON, and the benchmark binaries themselves do not link (no
# main). Import the target here so the tests build with BUILD_BENCHMARK=OFF.
find_package(benchmark REQUIRED)
