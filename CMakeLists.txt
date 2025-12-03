cmake_minimum_required(VERSION 3.15)
project(mini_faiss CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find pybind11
find_package(pybind11 CONFIG REQUIRED)

# Add the C++ extension module
pybind11_add_module(_core
    src/mini_faiss/_core.cpp
)

# Enable optimizations
if(MSVC)
    target_compile_options(_core PRIVATE /O2 /arch:AVX2)
else()
    target_compile_options(_core PRIVATE -O3 -march=native)
endif()

# Set output directory
set_target_properties(_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# Install target
install(TARGETS _core DESTINATION mini_faiss)
