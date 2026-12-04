#include <time.h>

#include <hip/hip_runtime_api.h>

#include "osmos/run/gpu.h"

/* a sleeping wait: polled for its first 50 us (a short wait - an LSA window's copy back - woken no later than the
   runtime's blocking sync woke it), then a backoff from 50 us doubling to 1 ms (test_sleep_gpu: ~1-3% of a core on a
   300 ms wait, a wake at most 1 ms late) */
#define GPU_WAIT_SPIN_NS 50000L
#define GPU_WAIT_MIN_NS 50000L
#define GPU_WAIT_MAX_NS 1000000L

bool gpu_sleep_on_waits(void) { return hipSetDeviceFlags(hipDeviceScheduleBlockingSync) == hipSuccess; }

bool gpu_alive(void) { return hipDeviceSynchronize() == hipSuccess; }

void *gpu_event_create(void)
{
  hipEvent_t ev = NULL;
  return hipEventCreateWithFlags(&ev, hipEventDisableTiming) == hipSuccess ? (void *)ev : NULL;
}

void gpu_event_destroy(void *ev)
{
  if (ev)
    hipEventDestroy((hipEvent_t)ev);
}

static hipError_t event_query(void *h) { return hipEventQuery((hipEvent_t)h); }
static hipError_t stream_query(void *h) { return hipStreamQuery((hipStream_t)h); }

/* poll query(h) until it is no longer not-ready: spin, or the first GPU_WAIT_SPIN_NS spun then the backoff */
static bool poll(hipError_t (*query)(void *), void *h, bool spin)
{
  hipError_t e;
  if (spin)
  {
    while ((e = query(h)) == hipErrorNotReady)
      ;
    return e == hipSuccess;
  }
  struct timespec t0, t;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  do
  {
    if ((e = query(h)) != hipErrorNotReady)
      return e == hipSuccess;
    clock_gettime(CLOCK_MONOTONIC, &t);
  } while ((t.tv_sec - t0.tv_sec) * 1000000000L + (t.tv_nsec - t0.tv_nsec) < GPU_WAIT_SPIN_NS);
  long ns = GPU_WAIT_MIN_NS;
  while ((e = query(h)) == hipErrorNotReady)
  {
    struct timespec ts = {0, ns};
    nanosleep(&ts, NULL);
    if (ns < GPU_WAIT_MAX_NS)
      ns = ns * 2 < GPU_WAIT_MAX_NS ? ns * 2 : GPU_WAIT_MAX_NS;
  }
  return e == hipSuccess;
}

bool gpu_event_wait(void *ev, bool spin) { return ev && poll(event_query, ev, spin); }

bool gpu_stream_wait(void *ev, void *stream, bool spin)
{
  if (!ev)
    return gpu_stream_drain(stream);
  if (hipEventRecord((hipEvent_t)ev, (hipStream_t)stream) != hipSuccess)
    return false;
  return gpu_event_wait(ev, spin);
}

/* the stream polled itself - no event recorded (a record per wait measured 2% of osmos1.7b's decode: kept_greedy's
   pick a step) */
bool gpu_stream_drain(void *stream) { return poll(stream_query, stream, false); }
