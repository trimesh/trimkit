/* runtime.c: the host's C (sandbox.cpp is its C++), beside wasm2c's runtime.
 * Compiled as wabt's, quietly, as the file it includes is (trimkit.toml).
 *
 * The guest's memory: wasm2c's memory runtime
 * (vendor/wabt/wasm2c/wasm-rt-mem-impl.c) with its allocations made by the
 * host's, through the module's allocation door (src/allocator.cpp), so a
 * guest that grows past what the system has gets a memory.grow that fails,
 * its out-of-memory and Python's MemoryError, never the kernel's SIGKILL.
 *
 * And each call's trap: the runtime keeps where a trap returns to in
 * thread-locals that C++ can't name the same way on every system (on Apple,
 * wasm-rt.h makes them plain globals in C++ and thread-locals in C), so the
 * setjmp that sets them is here, in C, and C++ includes none of the
 * runtime's internals (wasm-rt-impl.h, which also brings <windows.h>). */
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

#include "wasm-rt-exceptions.h"
#include "wasm-rt-impl.h"

int trimkit_guest_try(void (*run)(void* context), void* context);

/* `run(context)`, which a trap in the guest ends by returning here: the
 * trap's wasm_rt_trap_t, or 0 once `run` returned. Nothing `run` calls on the
 * way to the trap may need a destructor (POSIX's longjmp runs none) or be
 * noexcept (Windows' unwinds each frame, and a noexcept one terminates) */
int trimkit_guest_try(void (*run)(void* context), void* context) {
    const int trap = wasm_rt_impl_try();
    if (trap == 0) {
        run(context);
    }
    return trap;
}
