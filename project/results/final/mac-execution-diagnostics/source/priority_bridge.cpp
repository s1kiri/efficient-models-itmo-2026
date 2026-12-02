#include "threadpool.h"
extern "C" size_t enn_set_threads(int count) {
  auto* pool = executorch::extension::threadpool::get_threadpool();
  if (!pool) return 0;
  if (count > 0) pool->_unsafe_reset_threadpool(static_cast<uint32_t>(count));
  return pool->get_thread_count();
}

#include <pthread.h>
#include <sys/qos.h>
extern "C" unsigned enn_current_qos() { return qos_class_self(); }
extern "C" int enn_raise_qos() { return pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0); }
