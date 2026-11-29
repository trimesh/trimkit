/* memory.c: wasm2c's memory runtime (vendor/wabt/wasm2c/wasm-rt-mem-impl.c)
 * with its allocations made by the host's (sandbox.cpp), through the module's
 * allocation door (src/allocator.cpp): a guest that grows past what the
 * system has gets a memory.grow that fails, its out-of-memory and Python's
 * MemoryError, never the kernel's SIGKILL. Compiled as wabt's, quietly, as
 * the file it includes is (trimkit.toml). */
#include <stddef.h>
#include <stdlib.h>

void* trimkit_guest_calloc(size_t count, size_t size);
void* trimkit_guest_resize(void* block, size_t bytes);
void trimkit_guest_release(void* block);

/* the C library's own declarations came first, unrenamed */
#define calloc trimkit_guest_calloc
#define realloc trimkit_guest_resize
#define free trimkit_guest_release

#include "wasm-rt-mem-impl.c"
