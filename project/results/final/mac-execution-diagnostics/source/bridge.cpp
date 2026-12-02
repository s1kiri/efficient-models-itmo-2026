#include "threadpool.h"
extern "C" size_t enn_set_threads(int count) {
  auto* pool = executorch::extension::threadpool::get_threadpool();
  if (!pool) return 0;
  if (count > 0) pool->_unsafe_reset_threadpool(static_cast<uint32_t>(count));
  return pool->get_thread_count();
}
