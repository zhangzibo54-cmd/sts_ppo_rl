cmake_minimum_required(VERSION 3.21)
project(
        sts_lightspeed
        VERSION 0.2
        DESCRIPTION "High Performance, rng accurate implementation of Slay the Spire with tools for tree search and ml."
        LANGUAGES CXX)
include_directories(${CMAKE_SOURCE_DIR})
file (GLOB_RECURSE STS_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/sts/*.cpp")
file (GLOB_RECURSE STS_TEST_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/sts/*.cpp")

list(REMOVE_ITEM STS_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/sts/python_bindings.cpp")
list(REMOVE_ITEM STS_TEST_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/sts/python_bindings.cpp") 
list(FILTER STS_SOURCES EXCLUDE REGEX ".*\\.test\\.cpp")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_FLAGS  "-Wno-shift-count-overflow -Wno-deprecated -pthread")

find_package(Catch2 3 REQUIRED)

add_executable(tests ${STS_TEST_SOURCES})
target_include_directories(tests PUBLIC ./)
target_include_directories(tests PUBLIC third_party)
target_link_libraries(tests PRIVATE Catch2::Catch2WithMain)

add_executable(benchmark apps/benchmark.cpp ${STS_SOURCES})
target_include_directories(benchmark PUBLIC ./)
target_include_directories(benchmark PUBLIC third_party)

add_executable(battle-sim apps/battle-sim.cpp ${STS_SOURCES})
target_include_directories(battle-sim PUBLIC ./)
target_include_directories(battle-sim PUBLIC third_party)

add_executable(main apps/main.cpp ${STS_SOURCES})
target_include_directories(main PUBLIC ./)
target_include_directories(main PUBLIC third_party)


add_executable(benchmarkfor3 apps/benchmarkfor3.cpp ${STS_SOURCES})
target_include_directories(benchmarkfor3 PUBLIC ./)
target_include_directories(benchmarkfor3 PUBLIC third_party)

find_package(Python COMPONENTS Interpreter Development REQUIRED)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
find_package(pybind11 CONFIG REQUIRED)

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
pybind11_add_module(sts_module 
        sts/python_bindings.cpp 
        ${STS_SOURCES}
        )
target_compile_definitions(sts_module PRIVATE STS_PY_BINDING)
if(WIN32 AND MINGW)
    target_link_options(sts_module PRIVATE
        "-static-libgcc"
        "-static-libstdc++"
        "-Wl,-Bstatic,--whole-archive"
        "-lwinpthread"
        "-Wl,--no-whole-archive"
    )
endif()
target_include_directories(sts_module PRIVATE ./)
target_include_directories(sts_module PRIVATE third_party)
