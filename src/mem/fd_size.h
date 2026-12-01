/* cached fstat size lookup shared by src/mem/pool.c and src/mem/resident.c */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>

typedef struct FdSize
{
  int fd;
  uint64_t size;
} FdSize;

static inline bool fd_size(int fd, FdSize *cache, size_t *n_cache, size_t cap, uint64_t *out)
{
  for (size_t i = 0; i < *n_cache; i++)
    if (cache[i].fd == fd)
      return *out = cache[i].size, true;
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 0)
    return false;
  if (*n_cache < cap)
    cache[(*n_cache)++] = (FdSize){fd, (uint64_t)st.st_size};
  *out = (uint64_t)st.st_size;
  return true;
}
