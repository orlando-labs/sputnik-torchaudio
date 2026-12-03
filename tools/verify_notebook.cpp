#include "notebook/project.h"
#include "notebook/core/worker/process.h"
#include "notebook/core/worker/presentation.h"
#include <filesystem>
#include <iostream>
#include <chrono>
#include <algorithm>
#include <unistd.h>
using namespace sputnik::notebook;
using namespace sputnik::notebook::worker;
using namespace std::chrono_literals;
namespace fs = std::filesystem;
static Presentation receive(Process &process, RequestId request) {
  PresentationAssembler terminal(request.generation, request.request);
  const auto deadline = std::chrono::steady_clock::now() + 5min;
  while (std::chrono::steady_clock::now() < deadline) {
    auto message = process.receive(1s);
    if (!message) continue;
    if (message->kind == Kind::Error) throw std::runtime_error(message->fields.at(0));
    if (message->kind == Kind::Started || message->kind == Kind::Draining ||
        message->kind == Kind::LiveBegin || message->kind == Kind::LiveChunk || message->kind == Kind::LiveEnd) continue;
    if (auto result = terminal.accept(*message)) return std::move(*result);
  }
  throw std::runtime_error("notebook dataset operation timed out");
}
static void verify(const std::string &worker, const fs::path &book, bool offline) {
  const auto project = load_project(book);
  const auto scratch = fs::temp_directory_path() / ("audio-notebook-worker-" + std::to_string(getpid()));
  fs::create_directories(scratch);
  try {
    Process process;
    std::vector<std::string> grants{"ffi.call", "ffi.load", "fs.read", "fs.write", "fs.metadata", "random.secure"};
    if (!offline) grants.push_back("net.connect");
    process.start(worker, fs::canonical(scratch).string(), grants, project.directory.string());
    auto ready = process.receive(5s);
    if (!ready || ready->kind != Kind::Ready) throw std::runtime_error("worker failed to start");
    auto loaded = receive(process, process.send(Kind::Load, {project.directory.string(), "", "1"}));
    if (!loaded.environment_error.empty()) throw std::runtime_error(loaded.environment_error);
    const auto &cells = project.document.sheets[0].cells;
    auto first = std::find_if(cells.begin(), cells.end(), [](const auto &cell) { return cell.kind == "code"; });
    if (first == cells.end()) throw std::runtime_error("book has no code cell");
    auto result = receive(process, process.send(Kind::Run, {std::to_string(first->id), "1"}));
    if (!result.environment_error.empty()) throw std::runtime_error(result.environment_error);
    bool found = false;
    for (const auto &cell : result.cells) {
      if (!cell.error.empty()) throw std::runtime_error(cell.error);
      for (const auto &event : cell.output) {
        std::cout << event.text;
        if (event.text.find("60 recordings") != std::string::npos) found = true;
      }
    }
    if (!found || !fs::is_directory(project.directory / "resources/datasets/YESNO"))
      throw std::runtime_error("YESNO was not loaded into this book's resources");
    if (fs::exists(scratch / "resources")) throw std::runtime_error("dataset leaked into worker scratch directory");
    process.send(Kind::Shutdown); process.receive(5s);
    std::cout << "PASS real sputnikbook worker " << (offline ? "offline cache" : "download") << '\n';
  } catch (...) { fs::remove_all(scratch); throw; }
  fs::remove_all(scratch);
}
int main(int argc, char **argv) {
  try {
    if (argc != 3 && argc != 4) throw std::runtime_error("usage: verify_notebook WORKER BOOK [--offline]");
    verify(fs::canonical(argv[1]).string(), argv[2], argc == 4 && std::string(argv[3]) == "--offline");
    return 0;
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
