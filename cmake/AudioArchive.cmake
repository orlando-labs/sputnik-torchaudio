include_guard(GLOBAL)
list(APPEND CMAKE_PREFIX_PATH /opt/homebrew/opt/libarchive /usr/local/opt/libarchive
  /opt/homebrew/opt/openssl@3 /usr/local/opt/openssl@3)
# Also used by cmake -P, where imported library targets are unavailable.
find_path(AUDIO_ARCHIVE_HEADERS archive.h REQUIRED)
find_library(AUDIO_ARCHIVE_LIBRARY NAMES archive REQUIRED)
find_path(AUDIO_CRYPTO_HEADERS openssl/evp.h REQUIRED)
find_library(AUDIO_CRYPTO_LIBRARY NAMES crypto REQUIRED)
set(AUDIO_ARCHIVE_INCLUDE_DIRS ${AUDIO_ARCHIVE_HEADERS} ${AUDIO_CRYPTO_HEADERS})
set(AUDIO_ARCHIVE_LIBRARIES ${AUDIO_ARCHIVE_LIBRARY} ${AUDIO_CRYPTO_LIBRARY})
get_filename_component(archive_libdir "${AUDIO_ARCHIVE_LIBRARY}" DIRECTORY)
get_filename_component(crypto_libdir "${AUDIO_CRYPTO_LIBRARY}" DIRECTORY)
set(AUDIO_ARCHIVE_LIBRARY_DIRS ${archive_libdir} ${crypto_libdir})
