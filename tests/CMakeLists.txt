# Fast tests carry the label "unit"; run them with `ctest -L unit`.

# Open MPI binds the ranks of every test to the same first cores, so tests that
# run at the same time would share them.
set(PAROSOL_TEST_ENVIRONMENT PRTE_MCA_hwloc_default_binding_policy=none)

# parosol_mpi_test(<name> <target> LABEL <label> RANKS <n>... [ARGS <arg>...])
function(parosol_mpi_test name target)
    cmake_parse_arguments(T "" "LABEL" "RANKS;ARGS" ${ARGN})
    foreach(ranks ${T_RANKS})
        add_test(NAME ${name}_mpi_${ranks} COMMAND ${MPIEXEC_EXECUTABLE}
            ${MPIEXEC_NUMPROC_FLAG} ${ranks} ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:${target}> ${MPIEXEC_POSTFLAGS} ${T_ARGS})
        set_tests_properties(${name}_mpi_${ranks} PROPERTIES
            PROCESSORS ${ranks} TIMEOUT 30 LABELS ${T_LABEL}
            ENVIRONMENT "${PAROSOL_TEST_ENVIRONMENT}")
    endforeach()
endfunction()

foreach(test morton global_node_ids element_operator diagonal_mpi est_ev operator solver
        search_indexes halo multigrid threads)
    add_executable(${test}_test ${test}_test.cpp)
    target_link_libraries(${test}_test PRIVATE parosol_core)
endforeach()

add_executable(classic_format_test classic_format_test.cpp)
target_link_libraries(classic_format_test PRIVATE parosol_format)
# Without the solver: the adapter must not need it
add_executable(hdf5_test hdf5_test.cpp)
target_link_libraries(hdf5_test PRIVATE parosol_hdf5)

foreach(test morton global_node_ids element_operator)
    add_test(NAME ${test} COMMAND ${test}_test)
    set_tests_properties(${test} PROPERTIES LABELS unit)
endforeach()

parosol_mpi_test(diagonal diagonal_mpi_test LABEL unit RANKS 1 2 4)
parosol_mpi_test(octree_empty_partitions diagonal_mpi_test LABEL unit RANKS 1 2 4 ARGS 8)
parosol_mpi_test(est_ev est_ev_test LABEL unit RANKS 1 2 8)
parosol_mpi_test(halo halo_test LABEL unit RANKS 1 2 4 5 8)
parosol_mpi_test(hdf5 hdf5_test LABEL unit RANKS 1 2 4)
parosol_mpi_test(classic_format classic_format_test LABEL unit RANKS 1 2 4 5)
parosol_mpi_test(multigrid multigrid_test LABEL unit RANKS 1 2 4 5 8)
if(PAROSOL_OPENMP)
    parosol_mpi_test(threads threads_test LABEL unit RANKS 1 2 4)
    # Another test, with threads
    parosol_mpi_test(multigrid_threads multigrid_test LABEL unit RANKS 1 2)
    set_tests_properties(multigrid_threads_mpi_1 multigrid_threads_mpi_2 PROPERTIES
        ENVIRONMENT "${PAROSOL_TEST_ENVIRONMENT};OMP_NUM_THREADS=3" PROCESSORS 6)
endif()
parosol_mpi_test(search_indexes search_indexes_test LABEL unit RANKS 1 2 4 5)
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
