#include "ds4_impl.h"
#include "osmos/run/gpu.h"

/* the host's wait for the GPU, one place for all of the forward's (DESIGN.md). a decode-sized step - its routing
   pairs fewer than a layer's experts, the lane's small step - spins on the event: its waits are short and many, a
   sleep's wake longer than one; a prompt's step sleeps - its waits are long, the core is freed */
static bool spun(Forward *f) { return (uint64_t)f->step_n * (uint64_t)f->g->n_used < (uint64_t)f->g->n_experts; }

bool fwd_wait(Forward *f, hipEvent_t ev) { return gpu_event_wait(ev, spun(f)); }

bool fwd_settle(Forward *f) { return gpu_stream_wait(f->passed, NULL, spun(f)); }

bool fwd_settle_spin(Forward *f) { return gpu_stream_wait(f->passed, NULL, true); }
