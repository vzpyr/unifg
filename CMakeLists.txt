cmake_minimum_required(VERSION 3.25)
project(unifg VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
find_package(Vulkan REQUIRED)
find_package(X11 REQUIRED)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(unifg SHARED
    src/core.cpp
    src/dll.cpp
    src/afmf.cpp
    src/backend.cpp
    src/chains.cpp
    src/layer.cpp
    src/swapchain.cpp
    src/present.cpp
    src/overlay.cpp
    src/input.cpp
    src/imgui/imgui.cpp
    src/imgui/imgui_draw.cpp
    src/imgui/imgui_tables.cpp
    src/imgui/imgui_widgets.cpp
    src/imgui/imgui_impl_vulkan.cpp)

target_include_directories(unifg PRIVATE
    src
    src/imgui)

target_compile_definitions(unifg PRIVATE
    VK_NO_PROTOTYPES
    VK_USE_PLATFORM_XLIB_KHR
    VK_USE_PLATFORM_XCB_KHR)

target_link_libraries(unifg PRIVATE
    Vulkan::Headers
    X11::X11)

target_compile_options(unifg PRIVATE
    -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)

file(RELATIVE_PATH LAYER_LIBRARY_PATH
    "${CMAKE_INSTALL_FULL_DATADIR}/vulkan/implicit_layer.d"
    "${CMAKE_INSTALL_FULL_LIBDIR}/libunifg.so")

configure_file(unifg_layer.json.in
    "${CMAKE_CURRENT_BINARY_DIR}/unifg_layer.json" @ONLY)

install(TARGETS unifg LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/unifg_layer.json"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/vulkan/implicit_layer.d")
install(FILES LICENSE THIRD_PARTY_LICENSES
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/unifg")
