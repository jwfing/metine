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

function(add_metallib name std)
  set(out ${CMAKE_BINARY_DIR}/${name}.metallib)
  set(srcs)
  foreach(src ${ARGN})
    list(APPEND srcs ${CMAKE_SOURCE_DIR}/${src})
  endforeach()
  add_custom_command(OUTPUT ${out}
    COMMAND xcrun -sdk macosx metal -std=${std} -O3 ${srcs} -o ${out}
    DEPENDS ${srcs}
    COMMENT "metallib ${name}")
  add_custom_target(${name}_metallib DEPENDS ${out})
endfunction()

add_metallib(tensor_probe metal4.1 bench/tensor_probe.metal)
add_executable(tensor_probe bench/tensor_probe.mm)
add_dependencies(tensor_probe tensor_probe_metallib)
target_compile_definitions(tensor_probe PRIVATE TENSOR_PROBE_METALLIB="${CMAKE_BINARY_DIR}/tensor_probe.metallib")
target_link_libraries(tensor_probe "-framework Metal" "-framework Foundation")

add_metallib(gemm_bench metal4.1 bench/gemm_bench.metal)
add_executable(gemm_bench bench/gemm_bench.mm)
add_dependencies(gemm_bench gemm_bench_metallib)
target_compile_definitions(gemm_bench PRIVATE GEMM_BENCH_METALLIB="${CMAKE_BINARY_DIR}/gemm_bench.metallib")
target_link_libraries(gemm_bench "-framework Metal" "-framework Foundation")

add_metallib(gpu_bw metal4.1 bench/gpu_bw.metal)
add_executable(gpu_bw bench/gpu_bw.mm)
add_dependencies(gpu_bw gpu_bw_metallib)
target_compile_definitions(gpu_bw PRIVATE GPU_BW_METALLIB="${CMAKE_BINARY_DIR}/gpu_bw.metallib")
target_link_libraries(gpu_bw "-framework Metal" "-framework Foundation")

add_metallib(dispatch metal4.1 bench/dispatch.metal)
add_executable(dispatch_bench bench/dispatch_bench.mm)
add_dependencies(dispatch_bench dispatch_metallib)
target_compile_definitions(dispatch_bench PRIVATE DISPATCH_METALLIB="${CMAKE_BINARY_DIR}/dispatch.metallib")
target_link_libraries(dispatch_bench "-framework Metal" "-framework Foundation")

add_executable(m5e src/main.cpp src/json.cpp src/weights.cpp src/dequant.cpp src/tokenizer.mm src/chat.cpp
  src/qwen_ref.cpp src/sampler.cpp src/convert.cpp)
set_source_files_properties(src/tokenizer.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
target_link_libraries(m5e "-framework Foundation" "-framework Accelerate")
add_executable(dequant_dump tests/dequant_dump.cpp src/json.cpp src/weights.cpp src/dequant.cpp)
add_executable(qwen_ref_dump tests/qwen_ref_dump.cpp src/json.cpp src/weights.cpp src/dequant.cpp src/qwen_ref.cpp)
target_link_libraries(qwen_ref_dump "-framework Accelerate")
add_executable(sampler_dump tests/sampler_dump.cpp src/json.cpp src/sampler.cpp)
add_executable(tokenize_dump tests/tokenize_dump.mm src/json.cpp src/tokenizer.mm src/chat.cpp)
target_compile_options(tokenize_dump PRIVATE -fobjc-arc)
target_link_libraries(tokenize_dump "-framework Foundation")

add_metallib(gpu_rt_test metal4.1 tests/gpu_rt_test.metal)
add_executable(gpu_rt_test tests/gpu_rt_test.mm src/json.cpp src/weights.cpp src/gpu.mm)
add_dependencies(gpu_rt_test gpu_rt_test_metallib)
target_compile_options(gpu_rt_test PRIVATE -fobjc-arc)
target_compile_definitions(gpu_rt_test PRIVATE GPU_RT_TEST_METALLIB="${CMAKE_BINARY_DIR}/gpu_rt_test.metallib")
target_link_libraries(gpu_rt_test "-framework Metal" "-framework Foundation")

file(GLOB M5E_KERNELS CONFIGURE_DEPENDS RELATIVE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src/kernels/*.metal)
add_metallib(m5e metal4.1 ${M5E_KERNELS})
add_executable(kernel_test tests/kernel_test.mm src/json.cpp src/weights.cpp src/gpu.mm)
add_dependencies(kernel_test m5e_metallib)
target_compile_options(kernel_test PRIVATE -fobjc-arc)
target_compile_definitions(kernel_test PRIVATE M5E_METALLIB="${CMAKE_BINARY_DIR}/m5e.metallib")
target_link_libraries(kernel_test "-framework Metal" "-framework Foundation" "-framework Accelerate")
