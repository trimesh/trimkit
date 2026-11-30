/* runtime.c: wasm2c's runtime for the guest, in C beside the host's C++
 * (sandbox.cpp). Compiled as wabt's, quietly (trimkit.toml).
 *
 * All of it, its memory (wasm-rt-mem-impl.c) and its tables and traps
 * (wasm-rt-impl.c), allocates through the module's allocation door
 * (src/allocator.cpp, and sandbox.cpp's trimkit_guest_calloc): a guest that
 * grows past what the system has gets a memory.grow that fails, and an
 * instance that can't be made traps, each Python's MemoryError, never a
 * write through NULL or the kernel's SIGKILL.
 *
 * And each call's trap: the runtime keeps where a trap returns to in
 * thread-locals that C++ can't name the same way on every system (on Apple,
 * wasm-rt.h makes them plain globals in C++ and thread-locals in C), so the
 * setjmp that sets them is here, in C, and C++ includes none of the
 * runtime's internals (wasm-rt-impl.h, which also brings <windows.h>). */

/* the system's own declarations first, unrenamed */
#include <assert.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#endif

void* trimkit_guest_calloc(size_t count, size_t size);
void* trimkit_guest_resize(void* block, size_t bytes);
void trimkit_guest_release(void* block);

#define calloc trimkit_guest_calloc
#define realloc trimkit_guest_resize
#define free trimkit_guest_release

#include "wasm-rt-impl.c"
#include "wasm-rt-mem-impl.c"

#undef calloc
#undef realloc
#undef free

/* the one way the runtime may run in Python's process: memory from the door,
 * every access checked in code, and the call stack counted, so no signal
 * handler, guard page or segment register is ever touched. Which is also why
 * nothing calls wasm_rt_init or wasm_rt_init_thread: under this configuration
 * they set nothing up */
#if WASM_RT_USE_MMAP || !WASM_RT_MEMCHECK_BOUNDS_CHECK || !WASM_RT_STACK_DEPTH_COUNT || \
    WASM_RT_STACK_EXHAUSTION_HANDLER || WASM_RT_INSTALL_SIGNAL_HANDLER || WASM_RT_USE_SEGUE
#error "the guest's runtime must check bounds and count its stack (trimkit.toml, [upstream.wabt.defines])"
#endif

int trimkit_guest_try(void (*run)(void* context), void* context);

/* `run(context)`, which a trap in the guest ends by returning here: the
 * trap's wasm_rt_trap_t, or 0 once `run` returned, after which a trap has
 * nowhere to return to and aborts. Nothing `run` calls on the way to a trap
 * may need a destructor (POSIX's longjmp runs none), throw, or be noexcept
 * (Windows' longjmp unwinds each frame, and a noexcept one terminates) */
int trimkit_guest_try(void (*run)(void* context), void* context) {
    WASM_RT_SAVE_STACK_DEPTH();
    const int trap = WASM_RT_SETJMP(g_wasm_rt_jmp_buf);
    if (trap == 0) {
        run(context);
        g_wasm_rt_jmp_buf.initialized = false;
    }
    return trap;
}
