# Build the LibTorch examples of book section 15.4.
#   1. Download LibTorch (C++ distribution of PyTorch) from https://pytorch.org/get-started/locally/
#   2. mkdir build && cd build
#      cmake -DCMAKE_PREFIX_PATH=/path/to/libtorch ..
#      cmake --build . --config Release
#   3. ./run_traced_model ../../outputs/traced_seg_model.pt ../../outputs/cpp_input.raw
#      ./cpp_api_model
cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(dlwpt_libtorch)

find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_executable(run_traced_model run_traced_model.cpp)
target_link_libraries(run_traced_model "${TORCH_LIBRARIES}")
set_property(TARGET run_traced_model PROPERTY CXX_STANDARD 17)

add_executable(cpp_api_model cpp_api_model.cpp)
target_link_libraries(cpp_api_model "${TORCH_LIBRARIES}")
set_property(TARGET cpp_api_model PROPERTY CXX_STANDARD 17)
