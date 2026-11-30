// check/verify/sandbox.cpp: what a sandboxed library can do to the host
// (src/sandbox/sandbox.cpp), and what the host makes of it. The guest fails on
// purpose (src/sandbox/guest.cpp, SandboxSelfTest), and every failure must end as the
// error it is, in this process, with the next call working as ever. Each
// probe runs in a child of its own, so a probe the host gets wrong crashes
// that child and is named, not this program. Prints
// `check/verify/sandbox.cpp: NAME: what happened` for each probe that didn't
// end as it must, and exits 1 if any didn't. `uv run scripts test` runs it,
// and again on each bug planted in src/sandbox/sandbox.cpp (CODE_MUTANTS,
// "verify").
#include "../../src/trimkit.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using trimkit::SandboxSelfTest;

int failures = 0;

// how `call` ended, as the bindings would raise it
std::string ended(const std::function<void()>& call) {
    try {
        call();
    } catch (const std::bad_alloc&) {
        return "MemoryError";
    } catch (const std::invalid_argument& error) {
        return std::string("ValueError: ") + error.what();
    } catch (const std::runtime_error& error) {
        return std::string("RuntimeError: ") + error.what();
    }
    return "returned";
}

// a small mesh encoded and decoded, each in a fresh instance: what every probe
// must leave working
std::string round_trip() {
    const std::vector<float> points = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    const std::vector<std::uint32_t> triangles = {0, 1, 2};
    const std::vector<trimkit::DracoAttributeInput> attributes = {
        {points.data(), trimkit::DracoComponent::FLOAT32, 3, 0}};
    std::vector<char> encoded;
    std::string refusal;
    trimkit::sandbox_draco_encode(triangles, 3, attributes, -1, &encoded, &refusal);
    if (!refusal.empty() || encoded.empty()) {
        return "draco refused to encode: " + refusal;
    }
    trimkit::DracoDecoded decoded;
    trimkit::sandbox_draco_decode(reinterpret_cast<const std::uint8_t*>(encoded.data()), encoded.size(), &decoded);
    if (!decoded.refusal.empty() || decoded.faces.size() != 3 || decoded.points != 3) {
        return "draco decoded something else: " + decoded.refusal;
    }
    return "round trips";
}

// `call` in a child, which prints how it ended and then whether a round trip
// still works after it; that it ends as `wanted`, and the round trip works
void expect(const char* name, const std::function<void()>& call, const std::string& wanted) {
    int pipe_ends[2];
    if (pipe(pipe_ends) != 0) {
        std::printf("check/verify/sandbox.cpp: %s: no pipe\n", name);
        failures++;
        return;
    }
    const pid_t child = fork();
    if (child == 0) {
        ::close(pipe_ends[0]);
        const std::string said = ended(call) + "\n" + ended([] {
                                     const std::string trip = round_trip();
                                     if (trip != "round trips") {
                                         throw std::runtime_error(trip);
                                     }
                                 });
        (void)!::write(pipe_ends[1], said.data(), said.size());
        _exit(0);
    }
    ::close(pipe_ends[1]);
    std::string said;
    char chunk[512];
    for (ssize_t got = 0; (got = ::read(pipe_ends[0], chunk, sizeof(chunk))) > 0;) {
        said.append(chunk, static_cast<std::size_t>(got));
    }
    ::close(pipe_ends[0]);
    int status = 0;
    waitpid(child, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::printf("check/verify/sandbox.cpp: %s: the host crashed (%s %d)\n", name,
                    WIFSIGNALED(status) ? "signal" : "exit", WIFSIGNALED(status) ? WTERMSIG(status) : status);
        failures++;
        return;
    }
    const std::size_t line = said.find('\n');
    const std::string how = said.substr(0, line);
    const std::string after = line == std::string::npos ? "" : said.substr(line + 1);
    if (how.find(wanted) == std::string::npos) {
        std::printf("check/verify/sandbox.cpp: %s: ended as \"%s\", not %s\n", name, how.c_str(), wanted.c_str());
        failures++;
    } else if (after != "returned") {
        std::printf("check/verify/sandbox.cpp: %s: the next call failed: %s\n", name, after.c_str());
        failures++;
    } else {
        std::printf("  ok  %s: %s\n", name, how.c_str());
    }
}

void selftest(SandboxSelfTest kind) { trimkit::sandbox_selftest(kind); }

}  // namespace

int main() {
    expect("a round trip", [] {
        const std::string trip = round_trip();
        if (trip != "round trips") {
            throw std::runtime_error(trip);
        }
    }, "returned");
    expect("a read past its memory", [] { selftest(SandboxSelfTest::OUT_OF_BOUNDS); },
           "RuntimeError: the selftest crashed: it read or wrote outside its memory");
    expect("an abort", [] { selftest(SandboxSelfTest::UNREACHABLE); }, "RuntimeError: the selftest crashed: it aborted");
    expect("recursion past its call stack", [] { selftest(SandboxSelfTest::DEEP); },
           "RuntimeError: the selftest crashed: it nested too deeply");
    expect("more memory than a guest counts", [] { selftest(SandboxSelfTest::OUT_OF_MEMORY); }, "MemoryError");
    expect("a reply past its memory", [] { selftest(SandboxSelfTest::REPLY_PAST_MEMORY); },
           "RuntimeError: the selftest's reply lies outside its memory");
    expect("its memory grown to 4 GB", [] { selftest(SandboxSelfTest::GROW_PAST_4GB); }, "MemoryError");
    expect("operator new refused", [] { selftest(SandboxSelfTest::NEW_FAILS); }, "MemoryError");
    if (sizeof(std::size_t) == 8) {
        // a buffer the guest's 32 bits can't address, refused before a byte is read
        expect("a buffer past 4 GB", [] {
            static const std::uint8_t byte = 0;
            trimkit::DracoDecoded decoded;
            trimkit::sandbox_draco_decode(&byte, static_cast<std::size_t>(std::uint64_t{5} << 30), &decoded);
        }, "MemoryError");
    }
    // a draco stream that isn't one, refused by the guest as ValueError
    expect("garbage", [] {
        const std::uint8_t bytes[] = {'D', 'R', 'A', 'C', 'O', 2, 2, 1, 1, 0xff, 0xff};
        trimkit::DracoDecoded decoded;
        trimkit::sandbox_draco_decode(bytes, sizeof(bytes), &decoded);
        if (!decoded.refusal.empty()) {
            trimkit::refuse(decoded.refusal);
        }
    }, "ValueError: draco failed to decode");
    std::printf("%d probe(s) failed\n", failures);
    return failures == 0 ? 0 : 1;
}
