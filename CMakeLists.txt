cmake_minimum_required(VERSION 3.20)
project(bloom_tree_parquet LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Arrow REQUIRED)
find_package(Parquet REQUIRED)
find_package(Threads REQUIRED)

add_executable(parquet_bloom_selector
    src/main.cpp
)

target_include_directories(parquet_bloom_selector PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(parquet_bloom_selector PRIVATE
    -Wall
    -Wextra
    $<$<CONFIG:Release>:-O3 -march=native>
)

target_link_libraries(parquet_bloom_selector PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    Threads::Threads
)

add_executable(generate_parquet src/generate_data.cpp)
target_compile_options(generate_parquet PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3 -march=native>)
target_link_libraries(generate_parquet PRIVATE Arrow::arrow_shared Parquet::parquet_shared Threads::Threads)

add_library(streaming_bloom SHARED
    src/streaming_bloom_c_api.cpp
)

target_include_directories(streaming_bloom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(streaming_bloom PRIVATE
    -Wall
    -Wextra
    $<$<CONFIG:Release>:-O3 -march=native>
)

target_link_libraries(streaming_bloom PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    Threads::Threads
)

add_library(bloom_tree SHARED
    src/bloom_tree_c_api.cpp
)

target_include_directories(bloom_tree PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(bloom_tree PRIVATE
    -Wall
    -Wextra
    $<$<CONFIG:Release>:-O3 -march=native>
)

target_link_libraries(bloom_tree PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    Threads::Threads
)