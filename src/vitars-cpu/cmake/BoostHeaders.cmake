# Supply header-only Boost (ICL + Variant, all Dynarmic includes) in a
# pinned, reproducible way. Dynarmic calls find_package(Boost 1.57)
# and links Boost::boost; modern CMake/Boost no longer provide that
# target reliably, so Vitars owns this tiny config shim instead of
# depending on system Boost or FindBoost.
#
# Set VITARS_BOOST_DIR to a pre-fetched Boost tree (containing boost/).
# This build never downloads Boost: Cargo and CMake builds stay offline
# and locked, and CI restores the pinned headers explicitly.
set(VITARS_BOOST_VERSION "1.83.0")
if(DEFINED ENV{VITARS_BOOST_DIR} AND NOT VITARS_BOOST_DIR)
    set(VITARS_BOOST_DIR "$ENV{VITARS_BOOST_DIR}")
endif()

if(NOT VITARS_BOOST_DIR)
    message(FATAL_ERROR
        "Set VITARS_BOOST_DIR to a pre-fetched Boost ${VITARS_BOOST_VERSION} tree; "
        "this build never downloads Boost.")
endif()
set(_vitars_boost_root "${VITARS_BOOST_DIR}")

if(NOT EXISTS "${_vitars_boost_root}/LICENSE_1_0.txt")
    message(FATAL_ERROR "Boost LICENSE_1_0.txt missing under ${_vitars_boost_root}")
endif()
if(NOT EXISTS "${_vitars_boost_root}/boost/version.hpp")
    message(FATAL_ERROR "Boost headers not found under ${_vitars_boost_root}")
endif()
file(STRINGS "${_vitars_boost_root}/boost/version.hpp" _vitars_boost_version_line
     REGEX "#define BOOST_LIB_VERSION")
if(NOT _vitars_boost_version_line MATCHES "\"1_83\"")
    message(FATAL_ERROR
        "Boost headers under ${_vitars_boost_root} are not pinned 1.83.0: "
        "${_vitars_boost_version_line}")
endif()

set(_vitars_boost_config_dir "${CMAKE_BINARY_DIR}/vitars-boost-config")
file(MAKE_DIRECTORY "${_vitars_boost_config_dir}")
file(WRITE "${_vitars_boost_config_dir}/BoostConfig.cmake" "
if(Boost_FIND_COMPONENTS)
    message(FATAL_ERROR \"Vitars Boost shim is header-only; compiled components requested: \${Boost_FIND_COMPONENTS}\")
endif()
if(NOT TARGET Boost::boost)
    add_library(Boost::boost INTERFACE IMPORTED)
    set_target_properties(Boost::boost PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES \"${_vitars_boost_root}\")
endif()
set(Boost_FOUND TRUE)
set(Boost_INCLUDE_DIRS \"${_vitars_boost_root}\")
")
file(WRITE "${_vitars_boost_config_dir}/BoostConfigVersion.cmake" "
set(PACKAGE_VERSION \"${VITARS_BOOST_VERSION}\")
if(PACKAGE_VERSION VERSION_LESS PACKAGE_FIND_VERSION)
    set(PACKAGE_VERSION_COMPATIBLE FALSE)
else()
    set(PACKAGE_VERSION_COMPATIBLE TRUE)
    if(PACKAGE_VERSION VERSION_EQUAL PACKAGE_FIND_VERSION)
        set(PACKAGE_VERSION_EXACT TRUE)
    endif()
endif()
")
set(Boost_DIR "${_vitars_boost_config_dir}" CACHE PATH "Vitars Boost shim" FORCE)
