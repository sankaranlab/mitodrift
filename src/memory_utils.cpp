#include <Rcpp.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

// Return freed heap memory to the operating system.
//
// R allocates each per-locus vector (MB-sized) with malloc. After the first
// such block is freed, glibc's dynamic mmap threshold rises above that size,
// so later blocks come from the heap, and freed heap memory stays resident:
// the process keeps the peak of a transient stage (e.g. the EM E-step) as
// RSS for the rest of the run, stacked under the next stage's peak.
// malloc_trim(0) hands every free page back. It never touches live data, so
// it cannot change any result. Returns TRUE if memory was released; a no-op
// returning FALSE on non-glibc platforms.
// [[Rcpp::export]]
bool release_free_heap() {
#if defined(__GLIBC__)
    return malloc_trim(0) != 0;
#else
    return false;
#endif
}
