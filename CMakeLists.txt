cmake_minimum_required(VERSION 3.28)
project(m5e LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-mcpu=native -Wall -Wextra -Werror)

add_executable(cpu_bw bench/cpu_bw.c)

add_executable(gpu_info bench/gpu_info.mm)
target_link_libraries(gpu_info "-framework Metal" "-framework Foundation")
