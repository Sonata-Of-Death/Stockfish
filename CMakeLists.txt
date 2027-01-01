cmake_minimum_required(VERSION 3.24)
project(Stockfish LANGUAGES CXX)

option(STOCKFISH_USE_CUDA "Enable NVIDIA CUDA GPU support" ON)
option(STOCKFISH_EMBED_NNUE "Embed default NNUE network into Windows MSVC executable" ON)
option(STOCKFISH_BUILD_TESTS "Build host-side verification tests" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(STOCKFISH_USE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR "STOCKFISH_USE_CUDA is ON, but no CUDA compiler (nvcc) was found.")
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES 120)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    find_package(CUDAToolkit REQUIRED)
endif()

set(STOCKFISH_CORE_SOURCES
    src/attacks.cpp
    src/benchmark.cpp
    src/bitboard.cpp
    src/evaluate.cpp
    src/misc.cpp
    src/movegen.cpp
    src/movepick.cpp
    src/position.cpp
    src/search.cpp
    src/thread.cpp
    src/timeman.cpp
    src/tt.cpp
    src/uci.cpp
    src/ucioption.cpp
    src/tune.cpp
    src/syzygy/tbprobe.cpp
    src/nnue/nnue_accumulator.cpp
    src/nnue/nnue_misc.cpp
    src/nnue/network.cpp
    src/nnue/features/k32h3.cpp
    src/nnue/features/full_threats.cpp
    src/nnue/features/pp_3wide.cpp
    src/engine.cpp
    src/score.cpp
    src/memory.cpp
    src/gpu/gpu_batch_analyzer.cpp
)

set(STOCKFISH_SOURCES
    src/main.cpp
    ${STOCKFISH_CORE_SOURCES}
)

if(STOCKFISH_USE_CUDA)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/cuda_nnue.cu")
        list(APPEND STOCKFISH_SOURCES src/gpu/cuda_nnue.cu)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/gpu_evaluator.cpp")
        list(APPEND STOCKFISH_SOURCES src/gpu/gpu_evaluator.cpp)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/gpu_feature_index.cpp")
        list(APPEND STOCKFISH_SOURCES src/gpu/gpu_feature_index.cpp)
    endif()
endif()

if(NOT MSVC)
    find_package(Threads REQUIRED)
endif()

function(stockfish_apply_host_settings target_name)
    target_include_directories(${target_name} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    set_target_properties(${target_name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_BINARY_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${CMAKE_BINARY_DIR}"
    )
    target_compile_definitions(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:USE_POPCNT USE_PEXT USE_SSE2 USE_SSSE3 USE_SSE41 USE_AVX2>
    )
    if(WIN32)
        target_compile_definitions(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:NOMINMAX>
        )
    endif()
    if(MSVC)
        set_target_properties(${target_name} PROPERTIES
            MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
        )
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/O2 /arch:AVX2 /DNDEBUG /utf-8 /EHsc /permissive->
        )
        target_link_options(${target_name} PRIVATE /STACK:8388608)
        target_link_libraries(${target_name} PRIVATE shell32)
    else()
        target_compile_definitions(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:IS_64BIT>
        )
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-O3 -funroll-loops -fno-exceptions -fno-stack-protector -mavx2 -mbmi -mbmi2 -mpopcnt -msse4.1 -mssse3 -msse2 -DNDEBUG>
        )
        target_link_libraries(${target_name} PRIVATE Threads::Threads)
    endif()
endfunction()

add_executable(stockfish ${STOCKFISH_SOURCES})
stockfish_apply_host_settings(stockfish)

if(MSVC AND STOCKFISH_EMBED_NNUE)
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/evaluate.h" _sf_eval_h)
    string(REGEX MATCH "#define[ \t]+EvalFileDefaultName[ \t]+\"(nn-[0-9a-f]+\\.nnue)\"" _sf_nnue_match "${_sf_eval_h}")
    if(NOT CMAKE_MATCH_1)
        message(FATAL_ERROR "Failed to parse EvalFileDefaultName from src/evaluate.h")
    endif()
    set(STOCKFISH_NNUE_FILE "${CMAKE_MATCH_1}")
    set(STOCKFISH_NNUE_CANDIDATE "")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/${STOCKFISH_NNUE_FILE}")
        set(STOCKFISH_NNUE_CANDIDATE "${CMAKE_CURRENT_SOURCE_DIR}/src/${STOCKFISH_NNUE_FILE}")
    elseif(EXISTS "${CMAKE_BINARY_DIR}/${STOCKFISH_NNUE_FILE}")
        set(STOCKFISH_NNUE_CANDIDATE "${CMAKE_BINARY_DIR}/${STOCKFISH_NNUE_FILE}")
    endif()

    if(STOCKFISH_NNUE_CANDIDATE)
        file(TO_CMAKE_PATH "${STOCKFISH_NNUE_CANDIDATE}" STOCKFISH_EMBED_NNUE_PATH)
        configure_file(
            "${CMAKE_CURRENT_SOURCE_DIR}/src/nnue/nnue_embed_win.rc.in"
            "${CMAKE_BINARY_DIR}/nnue_embed_win.rc"
            @ONLY
        )
        target_sources(stockfish PRIVATE "${CMAKE_BINARY_DIR}/nnue_embed_win.rc")
        target_compile_definitions(stockfish PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:STOCKFISH_MSVC_EMBED_NNUE>
        )
        message(STATUS "Embedding default NNUE network into MSVC binary: ${STOCKFISH_EMBED_NNUE_PATH}")
    else()
        message(STATUS "STOCKFISH_EMBED_NNUE is ON, but ${STOCKFISH_NNUE_FILE} was not found in src/ or build dir; building without embedded network.")
    endif()
endif()

if(STOCKFISH_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_weight_export.cpp")
    add_executable(test_weight_export
        tests/test_weight_export.cpp
        ${STOCKFISH_CORE_SOURCES}
        src/gpu/gpu_feature_index.cpp
    )
    stockfish_apply_host_settings(test_weight_export)
endif()

if(STOCKFISH_USE_CUDA)
    set_target_properties(stockfish PROPERTIES CUDA_RUNTIME_LIBRARY Static)
    target_compile_definitions(stockfish PRIVATE USE_CUDA)
    if(MSVC)
        target_compile_options(stockfish PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler=/EHsc $<$<CONFIG:Debug>:-Xcompiler=/MTd>$<$<NOT:$<CONFIG:Debug>>:-Xcompiler=/MT>>
        )
    else()
        target_compile_options(stockfish PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3>
        )
    endif()
    target_link_libraries(stockfish PRIVATE CUDA::cudart_static)
endif()
