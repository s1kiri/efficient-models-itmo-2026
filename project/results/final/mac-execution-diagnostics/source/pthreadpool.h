#pragma once
// Minimal opaque declarations required by the upstream ThreadPool header.
struct pthreadpool;
typedef struct pthreadpool* pthreadpool_t;
extern "C" void pthreadpool_destroy(pthreadpool_t);
