cmake_minimum_required(VERSION 3.14)
project(apex CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)
find_package(Threads REQUIRED)

add_library(sim STATIC sim/simulator.cpp sim/fleet.cpp)
target_include_directories(sim PUBLIC sim)
target_link_libraries(sim PUBLIC Threads::Threads)

add_library(apex SHARED sim/c_api.cpp)
target_link_libraries(apex PRIVATE sim)

add_executable(drive sim/drive.cpp)
target_link_libraries(drive PRIVATE sim)
