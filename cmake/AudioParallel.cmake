include_guard(GLOBAL)

# ATen's OpenMP parallel_for is a serial inline fallback unless the extension
# itself is compiled with OpenMP. Use the provider's runtime, never a second
# Homebrew/system runtime in the same process. omp.h is a build-only SDK header.
function(audio_parallel prefix)
  set(flags)
  set(includes)
  set(names)
  set(libraries)
  set(library_dirs)
  list(GET TORCH_PROVIDER_INCLUDE_DIRS 0 torch_include)
  file(READ "${torch_include}/ATen/Config.h" config)
  if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Darwin" AND config MATCHES "#define AT_PARALLEL_OPENMP 1")
    set(runtime "${prefix}/lib/libomp.dylib")
    if(NOT EXISTS "${runtime}")
      # Homebrew keeps this runtime in a separate formula. Follow LibTorch's
      # actual import instead of selecting an arbitrary installed OpenMP.
      execute_process(COMMAND otool -L "${prefix}/lib/libtorch_cpu.dylib"
        OUTPUT_VARIABLE dependencies RESULT_VARIABLE dependency_status)
      if(dependency_status EQUAL 0 AND dependencies MATCHES "[ \t](/[^ \t\n]+/libomp\\.dylib)[ \t]+\\(compatibility")
        set(runtime "${CMAKE_MATCH_1}")
      endif()
    endif()
    if(EXISTS "${runtime}")
      file(REAL_PATH "${runtime}" runtime)
      get_filename_component(runtime_dir "${runtime}" DIRECTORY)
      unset(audio_omp_include CACHE)
      find_path(audio_omp_include omp.h HINTS "$ENV{TORCHAUDIO_OPENMP_INCLUDE}"
        "${runtime_dir}/../include" "${prefix}/include"
        /opt/homebrew/opt/libomp/include /usr/local/opt/libomp/include NO_CACHE)
      if(audio_omp_include)
        set(flags -Xpreprocessor -fopenmp)
        set(includes "${audio_omp_include}")
        set(names omp)
        # Some official wheels retain an unavailable build-machine LC_ID in
        # libomp. Link against a private copy whose ID is @rpath, then resolve
        # that ID to the original provider via the explicit runtime search path.
        # The provider binary is untouched and only one runtime is loaded.
        get_filename_component(audio_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
        set(link_dir "${audio_root}/build/openmp-link")
        file(MAKE_DIRECTORY "${link_dir}")
        file(SHA256 "${runtime}" runtime_hash)
        set(previous_hash "")
        if(EXISTS "${link_dir}/provider.sha256")
          file(READ "${link_dir}/provider.sha256" previous_hash)
        endif()
        if(NOT previous_hash STREQUAL runtime_hash OR NOT EXISTS "${link_dir}/libomp.dylib")
          file(COPY_FILE "${runtime}" "${link_dir}/libomp.dylib")
          execute_process(COMMAND install_name_tool -id @rpath/libomp.dylib "${link_dir}/libomp.dylib"
            COMMAND_ERROR_IS_FATAL ANY)
          file(WRITE "${link_dir}/provider.sha256" "${runtime_hash}")
        endif()
        set(libraries "${link_dir}/libomp.dylib")
        set(library_dirs "${link_dir}")
      endif()
    endif()
  endif()
  if(flags)
    message(STATUS "Audio extension parallel_for: OpenMP using ${libraries}")
  else()
    message(STATUS "Audio extension parallel_for: provider default (OpenMP extension flags unavailable)")
  endif()
  set(AUDIO_PARALLEL_CXX_FLAGS "${flags}" PARENT_SCOPE)
  set(AUDIO_PARALLEL_INCLUDE_DIRS "${includes}" PARENT_SCOPE)
  set(AUDIO_PARALLEL_NAMES "${names}" PARENT_SCOPE)
  set(AUDIO_PARALLEL_LIBRARIES "${libraries}" PARENT_SCOPE)
  set(AUDIO_PARALLEL_LIBRARY_DIRS "${library_dirs}" PARENT_SCOPE)
endfunction()
