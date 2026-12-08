cmake_minimum_required(VERSION 3.25)
project(VulkanInkFlow LANGUAGES C CXX)

find_package(Vulkan 1.3 REQUIRED COMPONENTS glslc)

include(FetchContent)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "")
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "")
set(GLFW_BUILD_TESTS OFF CACHE BOOL "")
set(GLFW_INSTALL OFF CACHE BOOL "")
FetchContent_Declare(glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(glfw)

foreach(shader IN ITEMS smoke jacobi wob)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/shaders/${shader}.comp.spv")
    add_custom_command(
        OUTPUT "${output}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
        COMMAND Vulkan::glslc --target-env=vulkan1.2
            "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}.comp" -o "${output}"
        DEPENDS Vulkan::glslc "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}.comp"
            "${CMAKE_CURRENT_SOURCE_DIR}/shaders/wob_layout.h"
        VERBATIM
    )
    list(APPEND shader_outputs "${output}")
endforeach()
add_custom_target(ink_flow_shaders DEPENDS ${shader_outputs})

add_executable(ink_flow src/main.cpp src/vulkan_context.cpp src/compute_smoke.cpp src/window.cpp
    src/simulation.cpp src/wob_benchmark.cpp src/compare_display.cpp)
target_compile_features(ink_flow PRIVATE cxx_std_17)
target_compile_definitions(ink_flow PRIVATE INK_FLOW_SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}/shaders")
target_link_libraries(ink_flow PRIVATE glfw Vulkan::Vulkan)
if(WIN32)
    find_path(INK_FLOW_RENDERDOC_INCLUDE_DIR renderdoc_app.h)
    if(INK_FLOW_RENDERDOC_INCLUDE_DIR)
        target_include_directories(ink_flow PRIVATE "${INK_FLOW_RENDERDOC_INCLUDE_DIR}")
        target_compile_definitions(ink_flow PRIVATE INK_FLOW_RENDERDOC_API)
    endif()
endif()
if(MINGW)
    # Keep this executable independent of other MinGW runtimes on Windows PATH.
    target_link_options(ink_flow PRIVATE -static)
endif()
add_dependencies(ink_flow ink_flow_shaders)
