# Exercise the executable's parser before it opens an input file.
function(run)
    execute_process(COMMAND "${PAROSOL}" ${ARGN}
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 10)
    set(result "${result}" PARENT_SCOPE)
    set(output "${output}" PARENT_SCOPE)
    set(error "${error}" PARENT_SCOPE)
endfunction()

# check_option(<option> <error message> <accepted output regex>
#              INVALID <value>... VALID <value>...)
function(check_option option message accepted)
    cmake_parse_arguments(C "" "" "INVALID;VALID" ${ARGN})
    foreach(value ${C_INVALID})
        run(${option} "${value}")
        if(NOT result STREQUAL "2" OR NOT output MATCHES "${message}")
            message(FATAL_ERROR "${option} '${value}' not rejected: status=${result}\n${output}\n${error}")
        endif()
    endforeach()

    run(${option})
    if(NOT result STREQUAL "2" OR NOT output MATCHES "usage:")
        message(FATAL_ERROR "${option} without value: status=${result}\n${output}\n${error}")
    endif()

    foreach(value ${C_VALID})
        run(${option} "${value}")
        string(REPLACE "VALUE" "${value}" expected "${accepted}")
        if(result STREQUAL "0" OR NOT output MATCHES "${expected}" OR NOT output MATCHES "No file given")
            message(FATAL_ERROR "${option} '${value}' not accepted: status=${result}\n${output}\n${error}")
        endif()
    endforeach()
endfunction()

check_option(--eigen-max-iterations "must be an integer from 2 to 1000"
    "Eigenvalue estimation iteration limit: VALUE"
    INVALID 0 1 -1 1001 invalid 2x 999999999999999999999999999999999
    VALID 2 100 1000)

check_option(--level "Level must be an integer from 1 to 16" "max. num. level: VALUE"
    INVALID 0 -1 17 invalid 3x 999999999999999999999999999999999
    VALID 1 6 16)

check_option(--tol "Tolerance must be a number between 0 and 1" "tolerance: VALUE"
    INVALID 0 -1e-6 1 2 invalid 1e-6x nan inf
    VALID 1e-08 0.5)

check_option(--max-iterations "Iteration limit must be an integer from 1 to 100000"
    "iteration limit: VALUE"
    INVALID 0 -1 100001 invalid 3x
    VALID 1 1000)

check_option(--degree "Smoother degree must be an integer from 1 to 100" "degree VALUE,"
    INVALID 0 -1 101 invalid 3x
    VALID 1 10 15)

check_option(--threads "Threads must be an integer from 1 to 4096" "No file given"
    INVALID 0 -1 4097 invalid 2x
    VALID 1 4)

run(--level 6)
if(NOT output MATCHES "Smoother: Chebyshev, degree 10, iteration limit: 1000")
    message(FATAL_ERROR "Unexpected smoother defaults:\n${output}")
endif()
if(NOT output MATCHES "Element matrix product: symmetric")
    message(FATAL_ERROR "Symmetric element product is not the default:\n${output}")
endif()
run(--dense-element-matrix)
if(result STREQUAL "0" OR NOT output MATCHES "Element matrix product: dense"
    OR NOT output MATCHES "No file given")
    message(FATAL_ERROR "--dense-element-matrix not accepted: status=${result}\n${output}\n${error}")
endif()
