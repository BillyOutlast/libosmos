#ifndef OSMOS_PROBE_H
#define OSMOS_PROBE_H

#include <stdbool.h>
#include <stdint.h>

typedef void (*OsmosProbe)(const char *step, int layer, int index, void *dev, uint64_t n, bool ints, void *arg);

#endif

/*
OsmosProbe
  a forward's window on its named steps, one shape for every family (DeepSeek's forward_probe, Qwen's
  q4x_forward_probe, Hy4's hy4_forward_probe): `step` the family's name for it, `layer` (-1: none), `index` (a
  position, a row - the family's meaning; -1: none), `dev` the step's device buffer of `n` values (int32 when `ints`,
  else F32), the GPU waited for before the call. a float step's buffer is what the forward reads next: a probe may
  write it and the forward goes on from what it wrote (a test's teacher forcing). a probe slows the forward and may
  take its unfused paths: for tests and calibration, never a served run.
*/
