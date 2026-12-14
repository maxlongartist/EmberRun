// Prefer an OS-backed read-only view for the resident prefix. No mapping
// extends past the configured prefix. The cold suffix still uses tiled reads.
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <sys/mman.h>
#endif
static unsigned char *map_prefix(FILE *src, long bytes) {
  if (!bytes || getenv("EMBER_NO_MAP"))
    return NULL;
#ifdef _WIN32
  HANDLE h = CreateFileMappingW((HANDLE)_get_osfhandle(_fileno(src)), NULL,
                                PAGE_READONLY, 0, 0, NULL);
  if (!h)
    return NULL;
  void *p = MapViewOfFile(h, FILE_MAP_READ, 0, 0, (SIZE_T)bytes);
  CloseHandle(h);
  return p;
#else
  void *p = mmap(NULL, bytes, PROT_READ, MAP_PRIVATE, fileno(src), 0);
  return p == MAP_FAILED ? NULL : p;
#endif
}
static void unmap_prefix(void *p, long bytes) {
#ifdef _WIN32
  (void)bytes;
  UnmapViewOfFile(p);
#else
  munmap(p, bytes);
#endif
}
