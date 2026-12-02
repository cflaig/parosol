# Fast tests carry the label "unit"; run them with `ctest -L unit`.

add_library(parosol_test_core STATIC
    ../src/fem.cpp ../src/Toolbox.cpp ../src/est_ev.cpp ../src/Chebyshev.cpp
    ../src/PCGSolver.cpp ../src/JacobiSmoother.cpp)
target_compile_features(parosol_test_core PUBLIC cxx_std_17)
target_include_directories(parosol_test_core PUBLIC ../src)
target_link_libraries(parosol_test_core PUBLIC Eigen3::Eigen MPI::MPI_CXX)

# parosol_mpi_test(<name> <target> LABEL <label> RANKS <n>... [ARGS <arg>...])
function(parosol_mpi_test name target)
    cmake_parse_arguments(T "" "LABEL" "RANKS;ARGS" ${ARGN})
    foreach(ranks ${T_RANKS})
        add_test(NAME ${name}_mpi_${ranks} COMMAND ${MPIEXEC_EXECUTABLE}
            ${MPIEXEC_NUMPROC_FLAG} ${ranks} ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:${target}> ${MPIEXEC_POSTFLAGS} ${T_ARGS})
        set_tests_properties(${name}_mpi_${ranks} PROPERTIES
            PROCESSORS ${ranks} TIMEOUT 30 LABELS ${T_LABEL})
    endforeach()
endfunction()

foreach(test global_node_ids element_operator diagonal_mpi est_ev operator solver
        search_indexes)
    add_executable(${test}_test ${test}_test.cpp)
    target_link_libraries(${test}_test PRIVATE parosol_test_core)
endforeach()

foreach(test global_node_ids element_operator)
    add_test(NAME ${test} COMMAND ${test}_test)
    set_tests_properties(${test} PROPERTIES LABELS unit)
endforeach()

parosol_mpi_test(diagonal diagonal_mpi_test LABEL unit RANKS 1 2 4)
parosol_mpi_test(octree_empty_partitions diagonal_mpi_test LABEL unit RANKS 1 2 4 ARGS 8)
parosol_mpi_test(est_ev est_ev_test LABEL unit RANKS 1 2 8)
parosol_mpi_test(search_indexes search_indexes_test LABEL unit RANKS 1 2 4)
foreach(test operator solver)
    parosol_mpi_test(${test} ${test}_test LABEL unit RANKS 1 2 4)
    parosol_mpi_test(${test}_dense ${test}_test LABEL unit RANKS 1 2 4
        ARGS --dense-element-matrix)
endforeach()

add_test(NAME cli COMMAND ${CMAKE_COMMAND}
    -DPAROSOL=$<TARGET_FILE:parosol> -P ${CMAKE_CURRENT_SOURCE_DIR}/cli_test.cmake)
set_tests_properties(cli PROPERTIES TIMEOUT 120 LABELS unit)

if(PAROSOL_ENABLE_CUDA)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import h5py; import numpy"
            RESULT_VARIABLE parosol_python_hdf5 OUTPUT_QUIET ERROR_QUIET)
        if(parosol_python_hdf5 EQUAL 0)
            add_test(NAME cuda_hdf5_adapter COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_hdf5_adapter.py")
            set_tests_properties(cuda_hdf5_adapter PROPERTIES LABELS unit)
        endif()
    endif()
endif()
