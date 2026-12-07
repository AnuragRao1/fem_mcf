cmake_minimum_required(VERSION 3.16)

project(MeanCurvatureFlow LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MFEM REQUIRED)

add_executable(mcf_walk mcf_walk.cpp)
target_link_libraries(mcf_walk PRIVATE ${MFEM_LIBRARIES})

add_executable(convert_gf_to_vtk convert_gf_to_vtk.cpp)
target_link_libraries(convert_gf_to_vtk PRIVATE ${MFEM_LIBRARIES})
