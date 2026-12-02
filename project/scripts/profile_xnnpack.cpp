// Native event profiling of the exact mobile PTE pair. No model re-export.
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/core/event_tracer.h>
#include <executorch/runtime/platform/platform.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

using namespace executorch::runtime;
using Clock = std::chrono::steady_clock;

struct Event {
  std::string name;
  bool delegate;
  int chain;
  uint32_t debug;
  uint64_t start;
  uint64_t end = 0;
};

class Trace final : public EventTracer {
 public:
  std::vector<Event> events;
  std::mutex mutex;
  void create_event_block(const char*) override {}
  EventTracerEntry start_profiling(const char* name, ChainID chain = kUnsetChainId,
                                    DebugHandle debug = kUnsetDebugHandle) override {
    std::lock_guard<std::mutex> lock(mutex);
    auto tick = et_pal_current_ticks();
    size_t id = events.size();
    events.push_back({name ? name : "<unnamed>", false,
                      chain == kUnsetChainId ? current_chain_id() : chain,
                      debug == kUnsetDebugHandle ? current_debug_handle() : debug, tick});
    return {static_cast<int64_t>(id), chain, debug, tick, DelegateDebugIdType::kNone};
  }
  EventTracerEntry start_profiling_delegate(const char* name, DelegateDebugIntId debug) override {
    auto entry = start_profiling(name);
    events[entry.event_id].delegate = true;
    return entry;
  }
  void end_profiling(EventTracerEntry entry) override {
    auto end = et_pal_current_ticks();
    std::lock_guard<std::mutex> lock(mutex);
    if (entry.event_id >= 0 && static_cast<size_t>(entry.event_id) < events.size())
      events[entry.event_id].end = end;
  }
  void end_profiling_delegate(EventTracerEntry entry, const void* = nullptr, size_t = 0) override {
    end_profiling(entry);
  }
  void log_profiling_delegate(const char* name, DelegateDebugIntId debug, et_timestamp_t start,
                               et_timestamp_t end, const void* = nullptr, size_t = 0) override {
    std::lock_guard<std::mutex> lock(mutex);
    events.push_back({name ? name : ("delegate:" + std::to_string(debug)), true,
                      current_chain_id(), current_debug_handle(), start, end});
  }
  void track_allocation(AllocatorID, size_t) override {}
  AllocatorID track_allocator(const char*) override { return 0; }
  Result<bool> log_evalue(const EValue&, LoggedEValueType) override { return true; }
  Result<bool> log_intermediate_output_delegate(const char*, DelegateDebugIntId,
      const executorch::aten::Tensor&) override { return true; }
  Result<bool> log_intermediate_output_delegate(const char*, DelegateDebugIntId,
      const ArrayRef<executorch::aten::Tensor>) override { return true; }
  Result<bool> log_intermediate_output_delegate(const char*, DelegateDebugIntId, const int&) override { return true; }
  Result<bool> log_intermediate_output_delegate(const char*, DelegateDebugIntId, const bool&) override { return true; }
  Result<bool> log_intermediate_output_delegate(const char*, DelegateDebugIntId, const double&) override { return true; }
  void set_delegation_intermediate_output_filter(EventTracerFilterBase*) override {}
};

std::string quote(const std::string& value) {
  std::string result = "\"";
  for (auto c : value) result += c == '"' ? "\"\"" : std::string(1, c);
  return result + "\"";
}

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: profile_xnnpack RESOURCES OUTPUT REPEATS PROFILE(0/1)\n";
    return 2;
  }
  std::string root = argv[1], output = argv[2];
  int repeats = std::stoi(argv[3]);
  bool profiling = std::stoi(argv[4]) != 0;
  constexpr int size = 256;
  std::vector<std::vector<float>> buffers(2, std::vector<float>(3 * size * size));
  std::vector<executorch::extension::TensorPtr> inputs;
  std::vector<std::string> input_names = {"coffee", "motorcycle"};
  for (size_t i = 0; i < buffers.size(); ++i) {
    std::ifstream file(root + "/" + input_names[i] + ".f32", std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(buffers[i].data()), buffers[i].size() * sizeof(float))) return 3;
    inputs.push_back(executorch::extension::make_tensor_ptr({1, 3, size, size}, buffers[i].data()));
  }
  std::vector<std::string> variants = {"fp32", "int8"};
  std::vector<std::unique_ptr<executorch::extension::Module>> modules;
  std::vector<Trace*> traces;
  for (const auto& variant : variants) {
    auto trace = profiling ? std::make_unique<Trace>() : nullptr;
    traces.push_back(trace.get());
    modules.push_back(std::make_unique<executorch::extension::Module>(root + "/" + variant + ".pte",
                          executorch::extension::Module::LoadMode::File, std::move(trace)));
    auto loaded = modules.back()->load_forward();
    if (loaded != Error::Ok) return 4;
  }
  auto forward = [&](int v, int input) {
    auto result = modules[v]->forward(*inputs[input]);
    if (!result.ok()) throw std::runtime_error("forward failed");
  };
  for (int i = 0; i < 5; ++i) for (int v = 0; v < 2; ++v) forward(v, i % 2);
  std::ofstream timing(output + "/timings.csv"), events(output + "/events.csv");
  if (!timing || !events) return 5;
  timing << "iteration,input,variant,wall_ms\n" << std::setprecision(12);
  events << "iteration,input,variant,name,delegate,chain,debug,start_ticks,end_ticks,ms\n" << std::setprecision(12);
  auto ratio = et_pal_ticks_to_ns_multiplier();
  for (int i = 0; i < repeats; ++i) {
    for (int order = 0; order < 2; ++order) {
      int v = (i / 2 + i % 2 + order) % 2;
      auto trace = traces[v];
      if (trace) trace->events.clear();
      auto start = Clock::now();
      forward(v, i % 2);
      double wall = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      timing << i << ',' << input_names[i % 2] << ',' << variants[v] << ',' << wall << '\n';
      if (trace) for (const auto& e : trace->events) {
        double ms = static_cast<double>(e.end - e.start) * ratio.numerator / ratio.denominator / 1e6;
        events << i << ',' << input_names[i % 2] << ',' << variants[v] << ',' << quote(e.name)
               << ',' << e.delegate << ',' << e.chain << ',' << e.debug << ','
               << e.start << ',' << e.end << ',' << ms << '\n';
      }
    }
    std::cerr << "paired " << i + 1 << '/' << repeats << '\n';
  }
  // Retain full float outputs outside all timing/profiling intervals.
  for (int v = 0; v < 2; ++v) for (int input = 0; input < 2; ++input) {
    auto result = modules[v]->forward(*inputs[input]);
    if (!result.ok()) return 6;
    auto tensor = result.get()[0].toTensor();
    std::ofstream file(output + "/" + variants[v] + "_" + input_names[input] + ".f32", std::ios::binary);
    file.write(static_cast<const char*>(tensor.const_data_ptr()), tensor.nbytes());
    if (!file) return 7;
  }
  std::cout << "recorded_native_events=" << (traces[0] ? traces[0]->events.size() : 0) << '\n';
}
