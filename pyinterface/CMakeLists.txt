# CMAKE File for "laplace" application building against an installed Trilinos

# Set the mininum cmake version
cmake_minimum_required(VERSION 3.23.0)

# Declare project (but don't process compilers yet)
project(laplace NONE)

# set(CMAKE_CXX_COMPILER /usr/bin/mpicxx)

# Disable Kokkos warning about not supporting C++ extensions
set(CMAKE_CXX_EXTENSIONS OFF)

# Get NGSolve
find_package(NGSolve REQUIRED COMPONENTS ngcomp)
IF(NOT NGSolve_FOUND)
  MESSAGE(FATAL_ERROR "Could not find NGSolve!")
ENDIF()

# Get Trilinos as one entity but require the packages being used
find_package(Trilinos REQUIRED COMPONENTS ShyLU_DDFROSch)
IF(NOT Trilinos_FOUND)
  MESSAGE(FATAL_ERROR "Could not find Trilinos!")
ENDIF()

MESSAGE("Flags: ${Trilinos_CXX_COMPILER_FLAGS} # ${NGSOLVE_COMPILE_FLAGS} # ${CMAKE_CXX_FLAGS}")

set(CMAKE_CXX_COMPILER ${Trilinos_CXX_COMPILER} )
set(CMAKE_C_COMPILER ${Trilinos_C_COMPILER} )

set(CMAKE_CXX_FLAGS  "${Trilinos_CXX_COMPILER_FLAGS} ${NGSOLVE_COMPILE_FLAGS} ${CMAKE_CXX_FLAGS}")
set(CMAKE_C_FLAGS  "${Trilinos_C_COMPILER_FLAGS} ${CMAKE_C_FLAGS}")

enable_language(CXX)

add_executable(laplace ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp)

target_include_directories(laplace PRIVATE ${NGSOLVE_INCLUDE_DIRS})
target_include_directories(laplace PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR} ${Trilinos_INCLUDE_DIRS} ${Trilinos_TPL_INCLUDE_DIRS})

target_link_libraries(laplace ngcomp ${NGSOLVE_PYTHON_LIBRARIES})
target_link_libraries(laplace ${Trilinos_LIBRARIES} ${Trilinos_TPL_LIBRARIES})
