#include <hip/hip_runtime_api.h>

#include "osmos/run/gpu.h"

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

bool gpu_stream_wait(void *ev, void *stream, bool spin)
{
  const hipStream_t st = (hipStream_t)stream;
  if (!spin || !ev)
    return hipStreamSynchronize(st) == hipSuccess;
  if (hipEventRecord((hipEvent_t)ev, st) != hipSuccess)
    return false;
  hipError_t e;
  while ((e = hipEventQuery((hipEvent_t)ev)) == hipErrorNotReady)
    ;
  return e == hipSuccess;
}
