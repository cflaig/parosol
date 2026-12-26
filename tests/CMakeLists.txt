# Fast tests carry the label "unit"; run them with `ctest -L unit`.

# Open MPI binds the ranks of every test to the same first cores, so tests that
# run at the same time would share them.
set(PAROSOL_TEST_ENVIRONMENT PRTE_MCA_hwloc_default_binding_policy=none)

# Registers a test once for every number of ranks; without MPI only for one rank.
# parosol_mpi_test(<name> <target> LABEL <label> RANKS <n>... [ARGS <arg>...]
#                  [THREADS <n>] [ALONE])
function(parosol_mpi_test name target)
    cmake_parse_arguments(T "ALONE" "LABEL;THREADS" "RANKS;ARGS" ${ARGN})
    set(environment ${PAROSOL_TEST_ENVIRONMENT})
    set(cores ${T_THREADS})
    if(T_THREADS)
        list(APPEND environment OMP_NUM_THREADS=${T_THREADS})
    else()
        set(cores 1)
    endif()
    foreach(ranks ${T_RANKS})
        if(PAROSOL_MPI)
            add_test(NAME ${name}_mpi_${ranks} COMMAND ${MPIEXEC_EXECUTABLE}
                ${MPIEXEC_NUMPROC_FLAG} ${ranks} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:${target}> ${MPIEXEC_POSTFLAGS} ${T_ARGS})
        elseif(ranks EQUAL 1)
            add_test(NAME ${name}_mpi_1 COMMAND ${target} ${T_ARGS})
        else()
            continue()
        endif()
        math(EXPR processors "${ranks} * ${cores}")
        set_tests_properties(${name}_mpi_${ranks} PROPERTIES
            PROCESSORS ${processors} TIMEOUT 30 LABELS ${T_LABEL}
            RUN_SERIAL "${T_ALONE}" ENVIRONMENT "${environment}")
    endforeach()
endfunction()

foreach(test communicator morton global_node_ids element_product diagonal_mpi spectrum operator solver
        search_indexes halo multigrid partition threads)
    add_executable(${test}_test ${test}_test.cpp)
    target_link_libraries(${test}_test PRIVATE parosol_core)
endforeach()

add_executable(classic_format_test classic_format_test.cpp)
target_link_libraries(classic_format_test PRIVATE parosol_format)
add_executable(analysis_test analysis_test.cpp)
target_link_libraries(analysis_test PRIVATE parosol_analysis)
# Without the solver: the adapter must not need it
add_executable(hdf5_test hdf5_test.cpp)
target_link_libraries(hdf5_test PRIVATE parosol_hdf5 parosol_parallel)

foreach(test morton element_product)
    add_test(NAME ${test} COMMAND ${test}_test)
    set_tests_properties(${test} PROPERTIES LABELS unit)
endforeach()

parosol_mpi_test(communicator communicator_test LABEL unit RANKS 1 2 4 5)
parosol_mpi_test(diagonal diagonal_mpi_test LABEL unit RANKS 1 2 4)
parosol_mpi_test(octree_empty_partitions diagonal_mpi_test LABEL unit RANKS 1 2 4 ARGS 8)
parosol_mpi_test(spectrum spectrum_test LABEL unit RANKS 1 2 8)
parosol_mpi_test(halo halo_test LABEL unit RANKS 1 2 4 5 8)
parosol_mpi_test(partition partition_test LABEL unit RANKS 1 2 4 5 8)
parosol_mpi_test(global_node_ids global_node_ids_test LABEL unit RANKS 1 2 4 5 8)
parosol_mpi_test(hdf5 hdf5_test LABEL unit RANKS 1 2 4)
parosol_mpi_test(classic_format classic_format_test LABEL unit RANKS 1 2 4 5)
parosol_mpi_test(analysis analysis_test LABEL unit RANKS 1 2 4)
parosol_mpi_test(multigrid multigrid_test LABEL unit RANKS 1 2 4 5 8)
if(PAROSOL_OPENMP)
    parosol_mpi_test(threads threads_test LABEL unit RANKS 1 2 4)
    # Another test, with threads
    parosol_mpi_test(multigrid_threads multigrid_test LABEL unit RANKS 1 2 THREADS 3)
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
