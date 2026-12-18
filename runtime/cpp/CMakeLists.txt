cmake_minimum_required(VERSION 3.15)
project(vit_deploy VERSION 0.0.1)

# Common setup
include("${CMAKE_CURRENT_SOURCE_DIR}/tools/cmake/common_setup.cmake")

add_executable(vit-infer ${sources})
# No stdc++fs: the runner deliberately avoids std::filesystem (see src/main.cpp).
target_link_libraries(vit-infer ${OpenCV_LIBS} ${BSNN_LIB} ${BSRPC_LIB} pthread dl)
target_link_opencv_sysroot_math(vit-infer)
target_link_options(vit-infer PRIVATE $<$<CONFIG:Release>:-s>)

install(TARGETS vit-infer DESTINATION ${CMAKE_CURRENT_SOURCE_DIR}/prebuild/app)
