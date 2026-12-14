// A single producer publishes immutable jobs. Each participant owns disjoint
// rows. Restrict polling workers to fully resident models so file I/O never
// stalls them.
#include <stdatomic.h>
#ifdef _WIN32
#include <windows.h>
typedef HANDLE Thread;
#define ENTRY DWORD WINAPI
#else
#include <pthread.h>
typedef pthread_t Thread;
#define ENTRY void *
#endif
enum { MAX_THREADS = 8 };
typedef struct {
  _Alignas(64) atomic_int go;
  Thread thread;
  int id;
} Worker;
static Worker workers[MAX_THREADS];
static int threads = 1;
typedef struct {
  float *y;
  const int8_t *q;
  const unsigned char *p;
  int rows, cols;
  float scale;
} Matrix;
static Matrix job;
static void compute(Matrix m, int first, int end) {
  int pitch = stride(m.cols);
  const unsigned char *p = m.p + first * pitch;
  for (int j = first; j < end; j++, p += pitch)
    m.y[j] =
        m.scale * (q4 ? dot4(p, m.q, m.cols)
                      : scalar(p) * dot(m.q, (const int8_t *)(p + 4), m.cols));
}
static void part(int i) {
  compute(job, job.rows * i / threads, job.rows * (i + 1) / threads);
}
static void relax_cpu(void) {
#if defined(__x86_64__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ volatile("yield");
#endif
}
static ENTRY worker(void *ptr) {
  Worker *w = ptr;
  for (;;) {
    int state;
    while (!(state = atomic_load_explicit(&w->go, memory_order_acquire)))
      relax_cpu();
    if (state < 0)
      return 0;
    part(w->id);
    atomic_store_explicit(&w->go, 0, memory_order_release);
  }
}
static void launch(int n) {
  threads = n;
  for (int i = 1; i < n; i++) {
    Worker *w = &workers[i];
    w->id = i;
#ifdef _WIN32
    w->thread = CreateThread(NULL, 0, worker, w, 0, NULL);
    if (!w->thread)
      fail("worker startup failed");
#else
    if (pthread_create(&w->thread, NULL, worker, w))
      fail("worker startup failed");
#endif
  }
}
static void dispatch(Matrix m) {
  if (threads == 1 || m.rows * m.cols < 200000) {
    compute(m, 0, m.rows);
    return;
  }
  job = m;
  for (int i = 1; i < threads; i++)
    atomic_store_explicit(&workers[i].go, 1, memory_order_release);
  part(0);
  for (int i = 1; i < threads; i++)
    while (atomic_load_explicit(&workers[i].go, memory_order_acquire))
      relax_cpu();
}
static void shutdown_workers(void) {
  for (int i = 1; i < threads; i++) {
    atomic_store(&workers[i].go, -1);
#ifdef _WIN32
    WaitForSingleObject(workers[i].thread, INFINITE);
    CloseHandle(workers[i].thread);
#else
    pthread_join(workers[i].thread, NULL);
#endif
  }
}
