# Built via the root CMakeLists with -DGLASS_BUILD_EXAMPLES=ON.
# Example 03 (glass::nvidia::) additionally needs -DGLASS_ENABLE_MATHDX=ON.

file(GLOB EXAMPLE_SOURCES CONFIGURE_DEPENDS "[0-9][0-9]_*.cu")

set(example_arch "${CMAKE_CUDA_ARCHITECTURES}")
if(example_arch STREQUAL "native")
    set(example_arch "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
endif()
if(NOT example_arch MATCHES "^([0-9]+)(-real|-virtual)?$")
    message(FATAL_ERROR "GLASS examples need one dispatch table: set -DCMAKE_CUDA_ARCHITECTURES to one numeric GPU architecture (e.g. 87)")
endif()
set(example_sm "${CMAKE_MATCH_1}0")

foreach(src ${EXAMPLE_SOURCES})
    get_filename_component(name ${src} NAME_WE)
    if(name STREQUAL "03_nvidia_gemm" AND NOT GLASS_ENABLE_MATHDX)
        continue()
    endif()
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE glass::glass)
    target_compile_definitions(${name} PRIVATE GLASS_TARGET_SM=${example_sm})
    set_target_properties(${name} PROPERTIES CUDA_ARCHITECTURES "${example_arch}" CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    if(name STREQUAL "03_nvidia_gemm")
        target_compile_definitions(${name} PRIVATE GLASS_BENCH_CUBLASDX)
        target_compile_options(${name} PRIVATE --expt-relaxed-constexpr)
    endif()
endforeach()
