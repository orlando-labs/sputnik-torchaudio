#include "bridge.h"
#include <archive.h>
#include <archive_entry.h>
#include <openssl/evp.h>
#include <filesystem>
#include <fstream>
#include <array>
using namespace sputnik_torch;
namespace {
namespace fs = std::filesystem;
void cancelled(SputnikCtx *cx) {
  require(!sputnik_task_cancelled(cx), "IOError", "dataset operation cancelled");
}
std::string hash_file(SputnikCtx *cx, const std::string &path) {
  std::ifstream input(path, std::ios::binary);
  require(input.good(), "IOError", "cannot open dataset archive");
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  require(hash && EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr) == 1, "IOError", "cannot initialize SHA256");
  std::vector<char> buffer(1024 * 1024);
  while (input) {
    cancelled(cx); input.read(buffer.data(), buffer.size());
    require(EVP_DigestUpdate(hash.get(), buffer.data(), input.gcount()) == 1, "IOError", "SHA256 failed");
  }
  require(input.eof(), "IOError", "cannot read dataset archive");
  unsigned char digest[EVP_MAX_MD_SIZE]; unsigned int length;
  require(EVP_DigestFinal_ex(hash.get(), digest, &length) == 1, "IOError", "SHA256 failed");
  std::string output; static const char hex[] = "0123456789abcdef";
  for (unsigned int i = 0; i < length; ++i) { output += hex[digest[i] >> 4]; output += hex[digest[i] & 15]; }
  return output;
}
void extract(SputnikCtx *cx, const std::string &file, const std::string &destination) {
  const auto root = fs::absolute(destination).lexically_normal();
  require(!fs::is_symlink(fs::symlink_status(root)), "IOError", "archive destination is a symbolic link");
  fs::create_directories(root);
  std::unique_ptr<archive, decltype(&archive_read_free)> input(archive_read_new(), archive_read_free);
  archive_read_support_filter_all(input.get()); archive_read_support_format_all(input.get());
  require(archive_read_open_filename(input.get(), file.c_str(), 1024 * 1024) == ARCHIVE_OK,
    "IOError", "cannot open dataset archive");
  archive_entry *entry;
  std::vector<char> buffer(1024 * 1024);
  int status;
  while ((status = archive_read_next_header(input.get(), &entry)) == ARCHIVE_OK) {
    cancelled(cx);
    const fs::path name(archive_entry_pathname(entry));
    require(!name.is_absolute() && !name.has_root_name(), "IOError", "absolute archive member rejected");
    const auto relative = name.lexically_normal();
    for (const auto &part : relative) require(part != "..", "IOError", "archive member escapes dataset directory");
    require(!archive_entry_symlink(entry) && !archive_entry_hardlink(entry), "IOError", "archive links are not supported");
    const auto target = root / relative;
    auto cursor = root;
    for (const auto &part : relative) {
      cursor /= part;
      require(!fs::is_symlink(fs::symlink_status(cursor)), "IOError", "archive destination contains a symbolic link");
    }
    if (archive_entry_filetype(entry) == AE_IFDIR) { fs::create_directories(target); continue; }
    require(archive_entry_filetype(entry) == AE_IFREG, "IOError", "unsupported archive member type");
    fs::create_directories(target.parent_path());
    // Match the dataset extraction contract: existing regular files are kept.
    if (fs::exists(target)) { require(fs::is_regular_file(target), "IOError", "archive member conflicts with a directory"); continue; }
    auto partial = target; partial += ".extracting";
    require(!fs::exists(partial) && !fs::is_symlink(fs::symlink_status(partial)), "IOError", "archive staging file already exists");
    try {
      std::ofstream output(partial, std::ios::binary | std::ios::trunc);
      require(output.good(), "IOError", "cannot create dataset member");
      la_ssize_t bytes;
      while ((bytes = archive_read_data(input.get(), buffer.data(), buffer.size())) > 0) {
        cancelled(cx); output.write(buffer.data(), bytes);
        require(output.good(), "IOError", "cannot write dataset member");
      }
      require(bytes == 0, "IOError", "corrupt dataset archive member");
      output.close(); require(output.good(), "IOError", "cannot close dataset member");
      fs::rename(partial, target);
    } catch (...) { std::error_code ignored; fs::remove(partial, ignored); throw; }
  }
  require(status == ARCHIVE_EOF, "IOError", "corrupt dataset archive");
}
}
extern "C" {
SputnikStatus sta_dataset_canonical(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] { argc_check(n, 1); *out = text(cx, fs::weakly_canonical(fs::absolute(string(cx, a[0]))).string()); });
}
SputnikStatus sta_dataset_sha256(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] { argc_check(n, 1); *out = text(cx, hash_file(cx, string(cx, a[0]))); });
}
SputnikStatus sta_dataset_extract(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] { argc_check(n, 2); extract(cx, string(cx, a[0]), string(cx, a[1])); *out = sputnik_make_null(cx); });
}
SputnikStatus sta_dataset_latin1(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 1);
    std::ifstream input(string(cx, a[0]), std::ios::binary);
    require(input.good(), "IOError", "cannot open dictionary");
    std::string utf8;
    char ch;
    while (input.get(ch)) {
      const auto byte = static_cast<unsigned char>(ch);
      if (byte < 128) utf8 += ch;
      else { utf8 += char(0xc0 | (byte >> 6)); utf8 += char(0x80 | (byte & 63)); }
      require(utf8.size() <= 256 * 1024 * 1024, "IOError", "dictionary exceeds text limit");
      if ((utf8.size() & 65535) == 0) cancelled(cx);
    }
    require(input.eof(), "IOError", "cannot read dictionary");
    *out = text(cx, utf8);
  });
}
}
