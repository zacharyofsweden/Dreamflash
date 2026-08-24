cmake_minimum_required(VERSION 3.16)
project(Dreamflash LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
find_package(Threads REQUIRED)

set(DREAMFLASH_SOURCES
    src/expert_io.c
    src/ftw1.c
    src/memory_manager.c
    src/pipelined_loader.c
    src/freetoken_plus_scheduler.c
    src/cpu_kernels.cpp
)

add_library(dreamflash_core STATIC ${DREAMFLASH_SOURCES})

if(WIN32)
    message(STATUS "Building Dreamflash Core for Windows (Win32 Overlapped IO)")
else()
    # io_uring is not implemented; the POSIX backend is synchronous pread.
    message(STATUS "Building Dreamflash Core for Linux / WSL2 (POSIX pread, synchronous)")
endif()

# The C engine had no caller of any kind until this target existed.
enable_testing()
add_executable(test_expert_io tests/test_expert_io.c)
target_link_libraries(test_expert_io PRIVATE dreamflash_core)
add_test(NAME expert_io COMMAND test_expert_io)

add_executable(test_ftw1 tests/test_ftw1.c)
target_link_libraries(test_ftw1 PRIVATE dreamflash_core)
add_test(NAME ftw1 COMMAND test_ftw1)

add_executable(test_cpu_kernels tests/test_cpu_kernels.cpp)
target_link_libraries(test_cpu_kernels PRIVATE dreamflash_core Threads::Threads)
add_test(NAME cpu_kernels COMMAND test_cpu_kernels)

add_executable(benchmark_cpu_kernels tools/benchmark_cpu_kernels.cpp)
target_link_libraries(benchmark_cpu_kernels PRIVATE dreamflash_core Threads::Threads)

add_executable(benchmark_ftw1_qd tools/benchmark_ftw1_qd.cpp)
target_link_libraries(benchmark_ftw1_qd PRIVATE Threads::Threads)
