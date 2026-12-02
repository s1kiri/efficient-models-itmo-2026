#include "threadpool.h"
#include <iostream>
int main() {
  auto* pool = executorch::extension::threadpool::get_threadpool();
  if (!pool) return 1;
  std::cout << "actual_default_threads=" << pool->get_thread_count() << std::endl;
}
