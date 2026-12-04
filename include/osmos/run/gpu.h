#ifndef GPU_H
#define GPU_H

#include <stdbool.h>

bool gpu_sleep_on_waits(void);
bool gpu_alive(void);
void *gpu_event_create(void);
void gpu_event_destroy(void *ev);
bool gpu_event_wait(void *ev, bool spin);
bool gpu_stream_wait(void *ev, void *stream, bool spin);
bool gpu_stream_drain(void *stream);

#endif

/*
gpu_sleep_on_waits
  the process's waits for the GPU sleep: the device scheduled blocking-sync, so hipEventSynchronize,
  hipStreamSynchronize and hipDeviceSynchronize put the waiting thread to sleep until the GPU passes them instead of
  spinning a core the GPU shares its package's power with (an event's own blocking-sync flag is not honoured - the
  device's is). call it before the process's first kernel: it takes after an allocation, not after a kernel has run.
  false: the runtime refused.

gpu_alive
  the GPU still usable after a failed call: every stream's work done, the device reporting no error - false after a
  sticky one (a kernel's fault: every later call fails the same way, so the process can only exit). not
  hipGetLastError's, whose last error may be a refused launch the caller has already reported.

gpu_event_wait / gpu_stream_wait / gpu_stream_drain
  wait for a recorded event (gpu_stream_wait: record ev on stream first), or for every earlier command of a stream
  (gpu_stream_drain: hipStreamQuery polled, no event recorded - hipStreamSynchronize's wait). spin: busy-poll (short
  decode waits). !spin: poll for 50 us, then with a bounded nanosleep backoff (~1-3% of a core) - never
  the runtime's blocking sync, whose KFD wait can lose its wakeup with other HIP processes on the GPU and sleep on
  past an idle queue for minutes. the engine's every stream and event wait is one of these; hipDeviceSynchronize
  (no event to poll) is left to a failed step's drain, profiling and load-time work.
*/
