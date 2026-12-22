// door.cpp: trimkit's C door, for hosts with no Python.
//
// Every part's functions and classes as plain C functions of arrays. It
// builds two ways, from the same code, in place of trimkit.cpp and numpy.hpp:
//
//   trimkit.wasm   `uv run scripts wasm` (scripts/builder.py, WASM_COMPILE):
//                  a WebAssembly module, for a browser or wasmtime, with
//                  src/wasm.hpp as its platform: one thread
//   native         a library the Rust crate links (`uv run scripts crate`),
//                  and the dev build's libtrimkit_door, which the tests call:
//                  every core, through parallel.hpp's pool
//
// What differs between the two is the host block below, and nothing else.
//
// How a host calls it:
//
//   - trimkit.wasm: instantiate it and call `_initialize` once, as for any
//     wasip1 reactor. It imports a few of wasip1's functions (clocks, stdio),
//     which a host may give as stubs.
//   - An array argument is a DoorArrayDescriptor (below): an address, a byte
//     count, a dtype, and a shape, what numpy's `__array_interface__` says of
//     an array, with nothing optional. Its fields are as wide as an address:
//     28 bytes in trimkit.wasm, 56 natively. In trimkit.wasm, memory for both
//     comes from `trimkit_alloc` and goes back with `trimkit_free`; natively
//     they are the host's own. A descriptor's address of 0 is an argument not
//     given (Python's None), and a list of arrays is the address of its first
//     descriptor and a count.
//   - Every operation returns an int32: on success the number of arrays it
//     answered with, else a DoorStatus below 0. `trimkit_reply` is the
//     address of that many descriptors, the answer's arrays, or on failure
//     one uint8 array, the reason in UTF-8. They are the door's, one reply
//     for each thread, valid until that thread's next operation ends
//     (`trimkit_alloc`, `trimkit_free` and `trimkit_reply` leave them be), so
//     an answer may be the next call's argument as it is: copy out what is
//     kept. An object (a scene, a tree) is answered as a (1,) handle, uint32
//     in trimkit.wasm and uint64 natively, which `trimkit_drop` frees.
//   - Any call may grow trimkit.wasm's memory, which detaches a JavaScript
//     view of the old buffer: make views after each call, never before it.
//   - A trap (stack overflow, a broken promise) leaves an instance of
//     trimkit.wasm unusable: drop it and instantiate again. Natively it ends
//     the process. Running out of memory is a DoorStatus, not a trap.
//   - Threads, natively: any thread may call at once, and objects never
//     change, so threads may share one. But never drop an object while
//     another call uses it. One instance of trimkit.wasm is one thread: never
//     call it reentrantly.
//
// Arguments are checked as numpy.hpp checks them, by trimkit.hpp's same
// checks and names, but must be exactly the documented dtype: nothing is
// converted. Natively draco runs in the sandbox, as it does in the Python
// module (src/sandbox/draco.hpp); in trimkit.wasm it runs directly, the
// module being the sandbox: decode untrusted draco in an instance of its own.
#include "contour.hpp"
#include "svgpath.hpp"
#include "trimkit.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

// -- The host: all that differs between trimkit.wasm and a native door ----------
//
// An export's attribute; whether an address the host gave can be read, which
// in trimkit.wasm is a bound on its one memory, and natively a host's own
// promise (Rust's types keep it); draco's encode and decode, run directly in
// trimkit.wasm, which is itself the sandbox, and natively in the sandbox, as
// the Python module runs them; and in trimkit.wasm, no Vulkan loader to open
// (src/vulkan/vulkan.hpp), so a scene asked to trace on a device answers on
// the CPU, as on a machine without one
#if defined(__wasm__)
#define TRIMKIT_EXPORT(name) extern "C" __attribute__((export_name(#name)))

extern "C" void* dlopen(const char* /*file*/, int /*mode*/) { return nullptr; }
extern "C" void* dlsym(void* /*library*/, const char* /*name*/) { return nullptr; }

namespace {

bool in_memory(std::uint64_t address, std::uint64_t bytes) {
    const std::uint64_t memory = std::uint64_t{__builtin_wasm_memory_size(0)} * 65536;
    return address <= memory && bytes <= memory - address;
}

void door_draco_decode(const std::uint8_t* buffer, std::size_t size, trimkit::DracoDecoded* decoded) {
    trimkit::draco_decode_mesh(buffer, size, decoded);
}

std::string door_draco_encode(const std::vector<std::uint32_t>& triangles, std::size_t count,
                              const std::vector<trimkit::DracoAttributeInput>& inputs, std::int64_t bits,
                              std::vector<char>* encoded) {
    return trimkit::draco_encode_mesh(triangles.data(), triangles.size(), count, inputs, bits, encoded);
}

}  // namespace
#else
#if defined(_WIN32)
#define TRIMKIT_EXPORT(name) extern "C" __declspec(dllexport)
#else
#define TRIMKIT_EXPORT(name) extern "C" __attribute__((visibility("default")))
#endif

namespace {

bool in_memory(std::uint64_t /*address*/, std::uint64_t /*bytes*/) { return true; }

void door_draco_decode(const std::uint8_t* buffer, std::size_t size, trimkit::DracoDecoded* decoded) {
    trimkit::sandbox_draco_decode(buffer, size, decoded);
}

std::string door_draco_encode(const std::vector<std::uint32_t>& triangles, std::size_t count,
                              const std::vector<trimkit::DracoAttributeInput>& inputs, std::int64_t bits,
                              std::vector<char>* encoded) {
    std::string refusal;
    trimkit::sandbox_draco_encode(triangles, count, inputs, bits, encoded, &refusal);
    return refusal;
}

}  // namespace
#endif

// -- The ABI ---------------------------------------------------------------------

// The dtypes an array may have: DracoComponent's, in its order, so a draco
// attribute's component is its dtype
enum class DoorDtype : std::uint8_t {
    INT8,
    UINT8,
    INT16,
    UINT16,
    INT32,
    UINT32,
    FLOAT32,
    INT64,
    UINT64,
    FLOAT64,
    BOOL
};
// each DoorDtype's C++ type, in its order
using DoorTypes = std::tuple<std::int8_t, std::uint8_t, std::int16_t, std::uint16_t, std::int32_t, std::uint32_t, float,
                             std::int64_t, std::uint64_t, double, bool>;
constexpr std::size_t DOOR_DTYPES = std::tuple_size_v<DoorTypes>;
static_assert(DOOR_DTYPES == trimkit::DRACO_COMPONENTS &&
                  static_cast<int>(DoorDtype::FLOAT32) == static_cast<int>(trimkit::DracoComponent::FLOAT32) &&
                  static_cast<int>(DoorDtype::BOOL) == static_cast<int>(trimkit::DracoComponent::BOOL),
              "a DoorDtype is the DracoComponent of the same number");
constexpr const char* DOOR_DTYPE_NAMES[DOOR_DTYPES] = {"int8",    "uint8", "int16",  "uint16",  "int32", "uint32",
                                                       "float32", "int64", "uint64", "float64", "bool"};

// One array, as an argument or an answer: `byte_length` bytes at `data`, an
// address the host can read, of `ndim` extents in `shape`, C order, the rest
// 0. `zero` is 0. Its fields are as wide as an address
struct DoorArrayDescriptor {
    std::uintptr_t data;
    std::size_t byte_length;
    std::uint8_t dtype;  // a DoorDtype
    std::uint8_t ndim;   // 0 to 4
    std::uint16_t zero;
    std::size_t shape[4];
};
static_assert(sizeof(std::size_t) == sizeof(std::uintptr_t) && (sizeof(std::size_t) == 4 || sizeof(std::size_t) == 8));
static_assert(sizeof(DoorArrayDescriptor) == (sizeof(std::size_t) == 4 ? 28 : 56) &&
                  alignof(DoorArrayDescriptor) == sizeof(std::size_t),
              "hosts lay a descriptor out as 7 little-endian uint32s in trimkit.wasm, and natively as two "
              "words, 4 bytes, 4 more natively and four words");

// An object's handle: as wide as an address, uint32 in trimkit.wasm
using DoorHandle = std::conditional_t<sizeof(void*) == 4, std::uint32_t, std::uint64_t>;

// What an operation returns when it fails: the reply is then the reason
// NOLINTNEXTLINE(performance-enum-size): an export's int32 result, as hosts read it
enum class DoorStatus : std::int32_t {
    INVALID_ARGUMENT = -1,  // an argument refused: Python's ValueError or TypeError
    OUT_OF_MEMORY = -2,     // more than memory holds: Python's MemoryError
    FAILED = -3,            // anything else: Python's RuntimeError
};

namespace {

using trimkit::refuse;

// T's DoorDtype: its place in DoorTypes
template <typename T, std::size_t I = 0>
constexpr DoorDtype dtype_of() {
    static_assert(I < DOOR_DTYPES, "a type with a DoorDtype");
    if constexpr (std::is_same_v<T, std::tuple_element_t<I, DoorTypes>>) {
        return static_cast<DoorDtype>(I);
    } else {
        return dtype_of<T, I + 1>();
    }
}

// -- In: the door ------------------------------------------------------------------

// An argument array read from its descriptor, its bytes inside memory and
// aligned for its items. An empty one's `data` is a valid address, never 0
struct DoorArray {
    const void* data = nullptr;
    DoorDtype dtype = DoorDtype::UINT8;
    std::size_t ndim = 0;
    std::size_t shape[4] = {0, 0, 0, 0};
    std::size_t size = 0;  // items

    template <typename T>
    const T* values() const {
        return static_cast<const T*>(data);
    }
};

// what an empty array points at: aligned for any item, never read
alignas(16) const unsigned char EMPTY_ARRAY[16] = {};

// what is at `address` in the module's memory, which `in_memory` has said it is in
const void* at_address(std::uint64_t address) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr): a host names memory by address, which is all a pointer is here
    return reinterpret_cast<const void*>(static_cast<std::uintptr_t>(address));
}

// a shape as numpy writes one, "(5, 2)" or "(5,)", with "*" for any extent (-1)
template <typename Extent>
std::string shape_text(const Extent* shape, std::size_t ndim) {
    std::string text = "(";
    for (std::size_t k = 0; k < ndim; k++) {
        const bool any = static_cast<std::int64_t>(shape[k]) < 0;
        text += (k == 0 ? "" : ", ") + (any ? std::string("*") : std::to_string(shape[k]));
    }
    return text + (ndim == 1 ? ",)" : ")");
}

// what an array is, for a message: "int64 of shape (5, 2)"
std::string describe(const DoorArray& array) {
    return std::string(DOOR_DTYPE_NAMES[static_cast<std::size_t>(array.dtype)]) + " of shape " +
           shape_text(array.shape, array.ndim);
}

// The array whose descriptor is at `address`, read once and checked against
// memory: refused, naming `name`, unless it is one
DoorArray read_descriptor(std::uint64_t address, const std::string& name) {
    if (address % alignof(DoorArrayDescriptor) != 0 || !in_memory(address, sizeof(DoorArrayDescriptor))) {
        refuse(name + "'s descriptor must be 4-byte aligned in memory");
    }
    DoorArrayDescriptor descriptor{};
    std::memcpy(&descriptor, at_address(address), sizeof(descriptor));
    if (descriptor.dtype >= DOOR_DTYPES || descriptor.ndim > 4 || descriptor.zero != 0) {
        refuse(name + "'s descriptor must have a dtype below " + std::to_string(DOOR_DTYPES) +
               ", at most 4 dimensions and a zero `zero`");
    }
    DoorArray array;
    array.dtype = static_cast<DoorDtype>(descriptor.dtype);
    array.ndim = descriptor.ndim;
    const std::size_t item = trimkit::DRACO_COMPONENT_BYTES[descriptor.dtype];
    std::uint64_t bytes = item;
    for (std::size_t k = 0; k < 4; k++) {
        if (k >= array.ndim && descriptor.shape[k] != 0) {
            refuse(name + "'s descriptor must leave the extents past its dimensions 0");
        }
        if (k < array.ndim && __builtin_mul_overflow(bytes, std::uint64_t{descriptor.shape[k]}, &bytes)) {
            bytes = std::numeric_limits<std::uint64_t>::max();
        }
        array.shape[k] = descriptor.shape[k];
    }
    if (bytes != descriptor.byte_length) {
        refuse(name + " must be " + std::to_string(bytes) + " bytes for its shape " +
               shape_text(array.shape, array.ndim) + ", not " + std::to_string(descriptor.byte_length));
    }
    array.size = static_cast<std::size_t>(bytes / item);
    if (bytes == 0) {
        array.data = EMPTY_ARRAY;
        return array;
    }
    if (descriptor.data == 0 || descriptor.data % item != 0 || !in_memory(descriptor.data, bytes)) {
        refuse(name + "'s data must be in memory, not at 0, and aligned to its " + std::to_string(item) +
               "-byte items");
    }
    array.data = at_address(descriptor.data);
    return array;
}

// whether a descriptor's address is an argument given, rather than None
bool given(const DoorArrayDescriptor* descriptor) { return descriptor != nullptr; }

// Item `i` of the list of descriptors at `first`, which must be given: the
// argument itself when `i` is 0
DoorArray read_given(const DoorArrayDescriptor* first, const std::string& name, std::size_t i = 0) {
    if (!given(first)) {
        refuse(name + " is required");
    }
    const std::uint64_t address = reinterpret_cast<std::uintptr_t>(first);
    return read_descriptor(address + (std::uint64_t{sizeof(DoorArrayDescriptor)} * i), name);
}

// An array's values, as numpy.hpp checks them: float64 finite and within
// COORDINATE_LIMIT, float32 finite, anything else as it is
template <typename T>
void check_values(const DoorArray& array, const std::string& name) {
    if constexpr (std::is_floating_point_v<T>) {
        constexpr bool WIDE = std::is_same_v<T, double>;
        const double limit = WIDE ? trimkit::COORDINATE_LIMIT : static_cast<double>(std::numeric_limits<float>::max());
        if (trimkit::count_beyond_in_parallel<T>(array.values<T>(), array.size, limit) != 0) {
            refuse(name + " must be finite" +
                   (WIDE ? std::string(" and within ") + trimkit::COORDINATE_LIMIT_TEXT : std::string()));
        }
    }
}

// An array argument viewed: exactly T, with the extents of `pattern` where
// they aren't -1, its values not looked at (numpy.hpp's `view`)
template <typename T>
DoorArray view(const DoorArray& array, std::initializer_list<std::int64_t> pattern, const std::string& name) {
    bool fits = array.dtype == dtype_of<T>() && array.ndim == pattern.size();
    std::size_t k = 0;
    for (const std::int64_t extent : pattern) {
        fits = fits && (extent < 0 || array.shape[k] == static_cast<std::size_t>(extent));
        k++;
    }
    if (!fits) {
        refuse(name + " must be " + DOOR_DTYPE_NAMES[static_cast<std::size_t>(dtype_of<T>())] + " of shape " +
               shape_text(pattern.begin(), pattern.size()) + ", not " + describe(array));
    }
    return array;
}

template <typename T>
DoorArray view(const DoorArrayDescriptor* descriptor, std::initializer_list<std::int64_t> pattern,
               const std::string& name) {
    return view<T>(read_given(descriptor, name), pattern, name);
}

// and read: for float64 finite and within COORDINATE_LIMIT, float32 finite
template <typename T>
DoorArray read(const DoorArray& array, std::initializer_list<std::int64_t> pattern, const std::string& name) {
    view<T>(array, pattern, name);
    check_values<T>(array, name);
    return array;
}

template <typename T>
DoorArray read(const DoorArrayDescriptor* descriptor, std::initializer_list<std::int64_t> pattern,
               const std::string& name) {
    return read<T>(read_given(descriptor, name), pattern, name);
}

// a mesh as read: its vertices in place, its faces as a library's indices
template <typename Index>
struct DoorMesh {
    const double* vertices = nullptr;
    std::size_t vertex_count = 0;
    std::vector<Index> faces;
};

// A mesh of `vertices_name` and `faces_name`: (n, 3) float64, and (m, 3)
// int64 faces as the index type a library uses, every index checked against
// the vertices as it is copied
template <typename Index>
DoorMesh<Index> read_mesh(const DoorArray& vertices_array, const DoorArray& faces_array,
                          const std::string& vertices_name, const std::string& faces_name) {
    const DoorArray vertices = read<double>(vertices_array, {-1, 3}, vertices_name);
    const DoorArray faces = read<std::int64_t>(faces_array, {-1, 3}, faces_name);
    return {vertices.values<double>(), vertices.shape[0],
            trimkit::read_indices<Index>(faces.values<std::int64_t>(), faces.shape[0], vertices.shape[0], faces_name)};
}

template <typename Index>
DoorMesh<Index> read_mesh(const DoorArrayDescriptor* vertices, const DoorArrayDescriptor* faces) {
    return read_mesh<Index>(read_given(vertices, "vertices"), read_given(faces, "faces"), "vertices", "faces");
}

// Every mesh of a list of `count` (vertices, faces) pairs, two descriptors
// each, named as "meshes[3][0]", before anything is built from any of them
template <typename Index>
std::vector<DoorMesh<Index>> read_meshes(const DoorArrayDescriptor* pairs, std::uint32_t count) {
    std::vector<DoorMesh<Index>> meshes(count);
    for (std::size_t m = 0; m < count; m++) {
        const std::string name = "meshes[" + std::to_string(m) + "]";
        meshes[m] = read_mesh<Index>(read_given(pairs, name + "[0]", 2 * m),
                                     read_given(pairs, name + "[1]", (2 * m) + 1), name + "[0]", name + "[1]");
    }
    return meshes;
}

// A query's instances: (k,) int64 `instance_index` and (k, 4, 4) float64
// `instance_matrices`, each None when not given, read as trimkit.hpp reads
// them: viewed, then copied and checked
trimkit::InstanceArrays view_instances(const DoorArrayDescriptor* matrices, const DoorArrayDescriptor* index) {
    trimkit::InstanceArrays arrays;
    if (given(index)) {
        const DoorArray read_index = read<std::int64_t>(index, {-1}, "instance_index");
        arrays.given_index = true;
        arrays.index = read_index.values<std::int64_t>();
        arrays.index_rows = read_index.shape[0];
    }
    if (given(matrices)) {
        // their values are checked as they are copied (read_instances)
        const DoorArray read_matrices = view<double>(matrices, {-1, 4, 4}, "instance_matrices");
        arrays.given_matrices = true;
        arrays.matrices = read_matrices.values<double>();
        arrays.matrix_rows = read_matrices.shape[0];
    }
    return arrays;
}

// Rays' origins or directions: float64 or float32, (n, 3), or (3,) for every
// ray. Their values are the unit's to check
trimkit::RayVectors read_rays(const DoorArrayDescriptor* descriptor, const std::string& name) {
    const DoorArray array = read_given(descriptor, name);
    const bool floats = array.dtype == DoorDtype::FLOAT64 || array.dtype == DoorDtype::FLOAT32;
    const bool rows = (array.ndim == 1 && array.shape[0] == 3) || (array.ndim == 2 && array.shape[1] == 3);
    if (!floats || !rows) {
        refuse(name + " must be float64 or float32 of shape (*, 3) or (3,), not " + describe(array));
    }
    trimkit::RayVectors rays;
    rays.data = array.data;
    rays.is_float32 = array.dtype == DoorDtype::FLOAT32;
    rays.one = array.ndim == 1;
    rays.count = rays.one ? 1 : array.shape[0];
    return rays;
}

// Boxes, in a shape `box_query_layout` takes (trimkit.hpp): queries of
// `dimension`, or with 0 a tree's own
struct DoorBoxQueries {
    const double* data = nullptr;
    trimkit::BoxQueryLayout layout;
};

DoorBoxQueries read_box_queries(const DoorArrayDescriptor* descriptor, std::size_t dimension, const std::string& name) {
    const DoorArray array = read_given(descriptor, name);
    DoorBoxQueries queries;
    queries.layout = trimkit::box_query_layout(array.shape, array.ndim, dimension);
    if (!queries.layout.valid || array.dtype != DoorDtype::FLOAT64) {
        refuse(name + " must be " + trimkit::box_query_shapes(dimension) + ", not " + describe(array));
    }
    check_values<double>(array, name);
    queries.data = array.values<double>();
    return queries;
}

// -- Out: the reply ----------------------------------------------------------------

// the element an output vector holds: T, or the T an unwritten one will
template <typename T>
struct OutputElement {
    using type = T;
};
template <typename T>
struct OutputElement<trimkit::Unset<T>> {
    using type = T;
};
template <typename T>
struct OutputElement<contour::UnwrittenValue<T>> {
    using type = T;
};

// An operation's answer: arrays the module holds, each a vector moved in
// whole, never copied, and the descriptors a host reads them by
class DoorReply {
public:
    // `values` as an array of `shape`, which must hold exactly them, viewed
    // `As` a type of the same size (uint64 indices that all fit in int64)
    template <typename As = void, typename T>
    void add(std::vector<T>&& values, std::initializer_list<std::size_t> shape) {
        using Element = typename OutputElement<T>::type;
        using Shown = std::conditional_t<std::is_void_v<As>, Element, As>;
        static_assert(sizeof(T) == sizeof(Shown) && sizeof(Shown) == sizeof(Element));
        hold(std::move(values), dtype_of<Shown>(), shape);
    }

    // `values` as rows of `row`'s shape, however many it holds
    template <typename As = void, typename T>
    void add_rows(std::vector<T>&& values, std::initializer_list<std::size_t> row) {
        std::size_t width = 1;
        for (const std::size_t extent : row) {
            width *= extent;
        }
        const std::size_t rows = values.size() / width;
        if (row.size() == 1) {
            add<As>(std::move(values), {rows, *row.begin()});
        } else {
            add<As>(std::move(values), {rows, *row.begin(), *(row.begin() + 1)});
        }
    }

    // `values` as an array of `dtype` and `shape`, which must hold exactly them
    template <typename T>
    void hold(std::vector<T>&& values, DoorDtype dtype, std::initializer_list<std::size_t> shape) {
        auto held = std::make_shared<std::vector<T>>(std::move(values));
        publish(held->data(), held->size() * sizeof(T), dtype, shape);
        held_.push_back(std::move(held));
    }

    // one value as a (1,) array: a handle, a count
    void add_scalar(std::uint32_t value) { add(std::vector<std::uint32_t>{value}, {1}); }

    void add_text(const std::string& text) { add(std::vector<std::uint8_t>(text.begin(), text.end()), {text.size()}); }

    std::int32_t count() const noexcept { return static_cast<std::int32_t>(descriptors_.size()); }
    const DoorArrayDescriptor* descriptors() const { return descriptors_.data(); }

private:
    // a descriptor of `bytes` at `data`, an address in memory: checked here, once for every array the module answers, to be
    // exactly what `shape` of `dtype` holds, so no host reads past its memory
    void publish(const void* data, std::size_t bytes, DoorDtype dtype, std::initializer_list<std::size_t> shape) {
        std::size_t items = 1;
        for (const std::size_t extent : shape) {
            items *= extent;
        }
        if (shape.size() > 4 || items * trimkit::DRACO_COMPONENT_BYTES[static_cast<std::size_t>(dtype)] != bytes) {
            throw std::logic_error("an output's shape is not its buffer's size");
        }
        DoorArrayDescriptor descriptor{};
        descriptor.data = reinterpret_cast<std::uintptr_t>(data);
        descriptor.byte_length = bytes;
        descriptor.dtype = static_cast<std::uint8_t>(dtype);
        descriptor.ndim = static_cast<std::uint8_t>(shape.size());
        std::copy(shape.begin(), shape.end(), descriptor.shape);
        descriptors_.push_back(descriptor);
    }

    std::vector<std::shared_ptr<void>> held_;
    std::vector<DoorArrayDescriptor> descriptors_;
};

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables): a reply for each thread, and one table

// this thread's last operation's answer, replaced only once the next has its
// own, so an argument may be an array of it; or when even a reason couldn't
// be allocated, out of memory
thread_local DoorReply published;
thread_local bool published_out_of_memory = false;

// The loading thread's reply made at load, while there is memory: a thread's
// first use of its reply registers its destructor, which allocates, and in
// trimkit.wasm's one thread that might otherwise first come with memory full
const bool LOADING_THREADS_REPLY = published.count() == 0;

// -- Objects -----------------------------------------------------------------------

// A RayScene: its meshes as bvh.cpp built them, and the top level it last
// placed, which a query naming the same instance bytes again reuses. Queries
// on other threads read and swap `last` whole, held `Exclusively` by
// `last_word`, as trimkit.cpp's RayScene holds its own
struct DoorRayScene {
    // each mesh's BVH built in place: a RayMeshes never moves
    explicit DoorRayScene(std::vector<trimkit::RayMeshInput> inputs) : meshes(std::move(inputs), /*use_gpu=*/false) {}

    trimkit::RayMeshes meshes;
    std::shared_ptr<const trimkit::RayTopLevel> last;
    std::atomic<std::uint32_t> last_word{0};

    std::size_t size() const { return meshes.size(); }
};

using DoorObject = std::variant<std::unique_ptr<DoorRayScene>, std::unique_ptr<trimkit::BoxTree>,
                                std::unique_ptr<trimkit::CollisionMeshes>>;

// every live object by its handle, which is never used again once dropped.
// Any thread may make, find or drop one, so each holds the table
// `Exclusively` by `objects_word`, never while an object is used or freed
std::map<DoorHandle, DoorObject> objects;
DoorHandle next_handle = 1;
std::atomic<std::uint32_t> objects_word{0};

// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

[[noreturn]] void refuse_handle(DoorHandle handle, const char* kind) {
    refuse("handle " + std::to_string(handle) + " is not a live " + kind);
}

template <typename T>
void add_object(DoorReply& reply, std::unique_ptr<T> object) {
    const trimkit::Exclusively hold(objects_word);
    if (next_handle == 0) {
        throw std::runtime_error("every handle has been used: instantiate the module again");
    }
    // answered first: an object is held only once its handle can reach the host
    const DoorHandle handle = next_handle++;
    reply.add(std::vector<DoorHandle>{handle}, {1});
    objects.emplace(handle, std::move(object));
}

// the live object of `handle`, refused unless it is a T, named `kind`
template <typename T>
T& object_of(DoorHandle handle, const char* kind) {
    T* found = nullptr;
    {
        const trimkit::Exclusively hold(objects_word);
        const auto entry = objects.find(handle);
        auto* held = entry == objects.end() ? nullptr : std::get_if<std::unique_ptr<T>>(&entry->second);
        found = held == nullptr ? nullptr : held->get();
    }
    if (found == nullptr) {
        refuse_handle(handle, kind);
    }
    return *found;
}

// no Ctrl-C to stop for: a call runs to its end
const trimkit::parallel::Stop NEVER_STOP{};

// The reply when even a reason can't be allocated: "out of memory", in
// memory the module holds from the start, so a host always has one to read
const DoorArrayDescriptor* out_of_memory_reply() {
    static const char TEXT[] = "out of memory";
    static const DoorArrayDescriptor REPLY = {reinterpret_cast<std::uintptr_t>(TEXT),
                                              sizeof(TEXT) - 1,
                                              static_cast<std::uint8_t>(DoorDtype::UINT8),
                                              1,
                                              0,
                                              {sizeof(TEXT) - 1, 0, 0, 0}};
    return &REPLY;
}

// A failure's `reason` as the reply, called inside its handler while the
// exception and its text are alive: nothing is allocated outside this try,
// so running out of memory here is the static reply, never a second throw
std::int32_t fail(DoorStatus status, const char* reason) noexcept {
    try {
        DoorReply failed;
        failed.add_text(reason);
        published = std::move(failed);
        published_out_of_memory = false;
        return static_cast<std::int32_t>(status);
    } catch (...) {
        published = DoorReply();
        published_out_of_memory = true;
        return static_cast<std::int32_t>(DoorStatus::OUT_OF_MEMORY);
    }
}

// An operation: `operation(reply)`, its answer published, or its failure as
// the reason, each exception as trimkit.cpp's caller would see it in Python
template <typename Operation>
std::int32_t answer(const Operation& operation) noexcept {
    try {
        DoorReply reply;
        operation(reply);
        published = std::move(reply);
        published_out_of_memory = false;
        return published.count();
    } catch (const std::invalid_argument& error) {
        return fail(DoorStatus::INVALID_ARGUMENT, error.what());
    } catch (const std::bad_alloc&) {
        return fail(DoorStatus::OUT_OF_MEMORY, "out of memory");
    } catch (const std::length_error& error) {
        return fail(DoorStatus::OUT_OF_MEMORY, error.what());
    } catch (const std::exception& error) {
        return fail(DoorStatus::FAILED, error.what());
    } catch (...) {
        return fail(DoorStatus::FAILED, "an exception of no standard type");
    }
}

}  // namespace

// NOLINTBEGIN(cppcoreguidelines-no-malloc, cppcoreguidelines-owning-memory): memory for hosts and xatlas, by address

// The allocator's door, which xatlas's blocks go through (src/xatlas.cpp):
// here plain realloc, as memory.grow refuses what doesn't fit
extern "C" void* trimkit_door_resize(void* block, std::size_t bytes) noexcept {
    return std::realloc(block, std::max<std::size_t>(bytes, 1));
}
extern "C" void trimkit_door_release(void* block) noexcept { std::free(block); }

// -- Memory and replies --------------------------------------------------------------

// `bytes` of the door's memory for a host to write arguments into, aligned
// for any item, or 0 when memory can't hold them: what a host of
// trimkit.wasm, which can't name its own memory, writes arguments into
TRIMKIT_EXPORT(trimkit_alloc) void* trimkit_alloc(std::size_t bytes) {
    return ::operator new(std::max<std::size_t>(bytes, 1), std::align_val_t{16}, std::nothrow);
}

// memory `trimkit_alloc` gave, back to the door
TRIMKIT_EXPORT(trimkit_free) void trimkit_free(void* block) { ::operator delete(block, std::align_val_t{16}); }

// NOLINTEND(cppcoreguidelines-no-malloc, cppcoreguidelines-owning-memory)

// the last operation's arrays: as many descriptors as it returned, or on
// failure the reason
TRIMKIT_EXPORT(trimkit_reply) const DoorArrayDescriptor* trimkit_reply() {
    return published_out_of_memory ? out_of_memory_reply() : published.descriptors();
}

// trimkit's version, as text
TRIMKIT_EXPORT(trimkit_version) std::int32_t trimkit_version() {
    return answer([](DoorReply& reply) { reply.add_text(TRIMKIT_VERSION); });
}

// An object's handle freed: its memory, and the handle with it
TRIMKIT_EXPORT(trimkit_drop) std::int32_t trimkit_drop(DoorHandle handle) {
    return answer([&](DoorReply& /*reply*/) {
        DoorObject dropped;  // freed once the table is let go
        bool found = false;
        {
            const trimkit::Exclusively hold(objects_word);
            const auto entry = objects.find(handle);
            found = entry != objects.end();
            if (found) {
                dropped = std::move(entry->second);
                objects.erase(entry);
            }
        }
        if (!found) {
            refuse_handle(handle, "object");
        }
    });
}

// How many meshes a scene holds, or boxes a tree: (1,) uint32
TRIMKIT_EXPORT(trimkit_size) std::int32_t trimkit_size(DoorHandle handle) {
    return answer([&](DoorReply& reply) {
        std::size_t size = 0;
        bool found = false;
        {
            const trimkit::Exclusively hold(objects_word);
            const auto entry = objects.find(handle);
            found = entry != objects.end();
            if (found) {
                size = std::visit([](const auto& held) { return held->size(); }, entry->second);
            }
        }
        if (!found) {
            refuse_handle(handle, "object");
        }
        reply.add_scalar(static_cast<std::uint32_t>(size));
    });
}

// -- contour -------------------------------------------------------------------------

// The surface of voxels: (n, 3) or (n, 4) int64 rows with optional (n,)
// float64 `weights`, or an (X, Y, Z) bool or float64 volume. Answers vertices
// (v, 3) float64, faces (f, 3) int64 and each vertex's source (v,) int64
TRIMKIT_EXPORT(trimkit_contour)
std::int32_t trimkit_contour(const DoorArrayDescriptor* voxels, const DoorArrayDescriptor* weights, double threshold) {
    return answer([&](DoorReply& reply) {
        const DoorArray array = read_given(voxels, "voxels");
        contour::VoxelInput input;
        input.threshold = threshold;
        if (array.ndim == 3) {
            if (given(weights)) {
                refuse("weights are for rows of voxels: a volume holds its own");
            }
            const bool occupancy = array.dtype == DoorDtype::BOOL;
            const DoorArray volume =
                occupancy ? read<bool>(array, {-1, -1, -1}, "voxels") : read<double>(array, {-1, -1, -1}, "voxels");
            input.form = occupancy ? contour::VoxelForm::OCCUPANCY_VOLUME : contour::VoxelForm::WEIGHT_VOLUME;
            // a bool array's bytes, each tested != 0, never read as bool
            input.occupancy = occupancy ? static_cast<const std::uint8_t*>(volume.data) : nullptr;
            input.volume_weights = occupancy ? nullptr : volume.values<double>();
            std::copy_n(volume.shape, 3, input.volume_shape);
        } else if (array.ndim == 2) {
            const DoorArray rows = read<std::int64_t>(array, {-1, -1}, "voxels");
            const std::size_t columns = rows.shape[1];
            if (columns != 3 && columns != 4) {
                refuse("voxels must be (n, 3) or (n, 4) rows, not (n, " + std::to_string(columns) + ")");
            }
            input.form = columns == 3 ? contour::VoxelForm::VOXEL_ROWS : contour::VoxelForm::RUN_ROWS;
            input.rows = rows.values<std::int64_t>();
            input.row_count = rows.shape[0];
            if (given(weights)) {
                const DoorArray row_weights = read<double>(weights, {-1}, "weights");
                if (row_weights.shape[0] != input.row_count) {
                    refuse("weights must be one per row: " + std::to_string(row_weights.shape[0]) + " for " +
                           std::to_string(input.row_count) + " rows");
                }
                input.row_weights = row_weights.values<double>();
            }
        } else {
            refuse(
                "voxels must be int64 rows of shape (n, 3) or (n, 4), or a bool or float64 volume of shape "
                "(X, Y, Z), not " +
                describe(array));
        }
        contour::SurfaceMesh mesh;
        const auto parallel = [&](std::size_t count, const auto& body) {
            trimkit::in_parallel(count, body, NEVER_STOP);
        };
        if (const char* problem = contour::surface(input, parallel, &mesh)) {
            refuse(problem);
        }
        const std::size_t vertex_count = mesh.vertex_sources.size();
        reply.add_rows(std::move(mesh.vertices), {3});
        reply.add_rows(std::move(mesh.faces), {3});
        reply.add(std::move(mesh.vertex_sources), {vertex_count});
    });
}

// -- svg -----------------------------------------------------------------------------

static_assert(svgpath::COORDINATE_LIMIT == trimkit::COORDINATE_LIMIT, "svgpath and the door share one bound");
static_assert(contour::WEIGHT_LIMIT == trimkit::COORDINATE_LIMIT, "contour and the door share one bound");

// SVG path data, (n,) uint8 UTF-8, parsed as an SVG renderer would, keeping
// everything before an error. Answers vertices (v, 2) float64 and each
// segment as three columns, the fields of Python's SvgSegment: kind (s,)
// uint8 (an SvgKind), points (s, 4) int64 and kind_data (s, 2) float64
TRIMKIT_EXPORT(trimkit_svg_parse) std::int32_t trimkit_svg_parse(const DoorArrayDescriptor* path) {
    return answer([&](DoorReply& reply) {
        const DoorArray text = read<std::uint8_t>(path, {-1}, "path");
        svgpath::SvgPath parsed;
        static_cast<void>(svgpath::parse(text.values<char>(), text.size, &parsed));
        const std::size_t count = parsed.segments.size();
        std::vector<std::uint8_t> kinds(count);
        std::vector<std::int64_t> points(4 * count);
        std::vector<double> kind_data(2 * count);
        for (std::size_t i = 0; i < count; i++) {
            kinds[i] = parsed.segments[i].kind;
            std::copy_n(parsed.segments[i].points, 4, &points[4 * i]);
            std::copy_n(parsed.segments[i].kind_data, 2, &kind_data[2 * i]);
        }
        reply.add_rows(std::move(parsed.vertices), {2});
        reply.add(std::move(kinds), {count});
        reply.add_rows(std::move(points), {4});
        reply.add_rows(std::move(kind_data), {2});
    });
}

// Vertices (v, 2) float64 and segments as `trimkit_svg_parse` answers them,
// written as SVG path data with `digits` significant digits, 1 to 17. Answers
// the text, (n,) uint8 UTF-8
TRIMKIT_EXPORT(trimkit_svg_string)
std::int32_t trimkit_svg_string(const DoorArrayDescriptor* vertices, const DoorArrayDescriptor* kinds,
                                const DoorArrayDescriptor* points, const DoorArrayDescriptor* kind_data,
                                std::int32_t digits) {
    return answer([&](DoorReply& reply) {
        if (digits < 1 || digits > 17) {
            refuse("digits must be from 1 to 17");
        }
        const DoorArray read_vertices = read<double>(vertices, {-1, 2}, "vertices");
        const DoorArray read_kinds = read<std::uint8_t>(kinds, {-1}, "kinds");
        const std::size_t count = read_kinds.shape[0];
        const auto counted = static_cast<std::int64_t>(count);
        const DoorArray read_points = read<std::int64_t>(points, {counted, 4}, "points");
        // what format reads of it, it checks (numpy.hpp reads the records unchecked)
        const DoorArray read_kind_data = view<double>(kind_data, {counted, 2}, "kind_data");
        svgpath::SvgPath path;
        path.vertices.assign(read_vertices.values<double>(), read_vertices.values<double>() + read_vertices.size);
        path.segments.resize(count);
        for (std::size_t i = 0; i < count; i++) {
            svgpath::SvgSegment& segment = path.segments[i];
            std::memset(&segment, 0, sizeof(segment));
            segment.kind = read_kinds.values<std::uint8_t>()[i];
            std::copy_n(read_points.values<std::int64_t>() + (4 * i), 4, segment.points);
            std::copy_n(read_kind_data.values<double>() + (2 * i), 2, segment.kind_data);
        }
        std::string written;
        std::size_t refused = 0;
        if (const char* refusal = svgpath::format(&path, digits, &written, &refused)) {
            refuse(refused < count ? "segment " + std::to_string(refused) + ": " + refusal : std::string(refusal));
        }
        reply.add_text(written);
    });
}

// -- bvh -----------------------------------------------------------------------------

// A RayScene of `count` meshes, (vertices, faces) pairs: answers its handle
TRIMKIT_EXPORT(trimkit_ray_scene_new)
std::int32_t trimkit_ray_scene_new(const DoorArrayDescriptor* meshes, std::uint32_t count) {
    return answer([&](DoorReply& reply) {
        std::vector<DoorMesh<std::uint64_t>> mesh_list = read_meshes<std::uint64_t>(meshes, count);
        std::vector<trimkit::RayMeshInput> inputs(mesh_list.size());
        for (std::size_t m = 0; m < mesh_list.size(); m++) {
            inputs[m] = {mesh_list[m].vertices, mesh_list[m].vertex_count, std::move(mesh_list[m].faces)};
        }
        auto scene = std::make_unique<DoorRayScene>(std::move(inputs));
        // the default instances, each mesh once where it is, placed now
        scene->last = scene->meshes.place(
            trimkit::read_instances(trimkit::InstanceArrays{}, scene->meshes.size(), /*rigid=*/false));
        add_object(reply, std::move(scene));
    });
}

namespace {

// the top level for these instances: the one last placed if they are its
// exact bytes, else a new one, remembered
std::shared_ptr<const trimkit::RayTopLevel> top_level(DoorRayScene& scene, const DoorArrayDescriptor* matrices,
                                                      const DoorArrayDescriptor* index) {
    const trimkit::InstanceArrays arrays = view_instances(matrices, index);
    std::shared_ptr<const trimkit::RayTopLevel> last;
    {
        const trimkit::Exclusively hold(scene.last_word);
        last = scene.last;
    }
    if (trimkit::same_instances(arrays, trimkit::RayMeshes::placed_from(*last))) {
        return last;
    }
    std::shared_ptr<const trimkit::RayTopLevel> built =
        scene.meshes.place(trimkit::read_instances(arrays, scene.meshes.size(), /*rigid=*/false));
    {
        const trimkit::Exclusively hold(scene.last_word);
        last = std::exchange(scene.last, built);  // the one replaced, freed once let go
    }
    return built;
}

}  // namespace

// The boxes a query with these instances culls rays by: (k, 2, 3) float64
TRIMKIT_EXPORT(trimkit_ray_scene_boxes)
std::int32_t trimkit_ray_scene_boxes(DoorHandle handle, const DoorArrayDescriptor* instance_matrices,
                                     const DoorArrayDescriptor* instance_index) {
    return answer([&](DoorReply& reply) {
        const DoorRayScene& scene = object_of<DoorRayScene>(handle, "RayScene");
        reply.add_rows(scene.meshes.boxes(trimkit::read_instances(view_instances(instance_matrices, instance_index),
                                                                  scene.meshes.size(), /*rigid=*/false)),
                       {2, 3});
    });
}

// Every crossing of each ray, nearest first, at most `maximum_hits` a ray, 0
// for all of them: answers rays, instances and faces (k,) int64, and
// distances (k,) float64
TRIMKIT_EXPORT(trimkit_ray_scene_intersect)
std::int32_t trimkit_ray_scene_intersect(DoorHandle handle, const DoorArrayDescriptor* origins,
                                         const DoorArrayDescriptor* directions,
                                         const DoorArrayDescriptor* instance_matrices,
                                         const DoorArrayDescriptor* instance_index, std::uint32_t maximum_hits) {
    return answer([&](DoorReply& reply) {
        DoorRayScene& scene = object_of<DoorRayScene>(handle, "RayScene");
        const std::size_t most = maximum_hits == 0 ? std::numeric_limits<std::size_t>::max() : maximum_hits;
        const trimkit::RayVectors origin_rows = read_rays(origins, "origins");
        const trimkit::RayVectors direction_rows = read_rays(directions, "directions");
        const std::size_t n = trimkit::count_rays(origin_rows, direction_rows);
        const std::shared_ptr<const trimkit::RayTopLevel> top = top_level(scene, instance_matrices, instance_index);
        trimkit::RayCrossings columns;
        static_cast<void>(scene.meshes.intersect(*top, origin_rows, direction_rows, n, most, NEVER_STOP, &columns));
        const std::size_t total = columns.rays.size();
        reply.add(std::move(columns.rays), {total});
        reply.add(std::move(columns.instances), {total});
        reply.add(std::move(columns.faces), {total});
        reply.add(std::move(columns.distances), {total});
    });
}

// Whether each ray crosses anything: (n,) bool
TRIMKIT_EXPORT(trimkit_ray_scene_intersect_any)
std::int32_t trimkit_ray_scene_intersect_any(DoorHandle handle, const DoorArrayDescriptor* origins,
                                             const DoorArrayDescriptor* directions,
                                             const DoorArrayDescriptor* instance_matrices,
                                             const DoorArrayDescriptor* instance_index) {
    return answer([&](DoorReply& reply) {
        DoorRayScene& scene = object_of<DoorRayScene>(handle, "RayScene");
        const trimkit::RayVectors origin_rows = read_rays(origins, "origins");
        const trimkit::RayVectors direction_rows = read_rays(directions, "directions");
        const std::size_t n = trimkit::count_rays(origin_rows, direction_rows);
        const std::shared_ptr<const trimkit::RayTopLevel> top = top_level(scene, instance_matrices, instance_index);
        std::vector<std::uint8_t> hits;
        static_cast<void>(scene.meshes.intersect_any(*top, origin_rows, direction_rows, n, NEVER_STOP, &hits));
        reply.add<bool>(std::move(hits), {n});
    });
}

// Boxes from (n, 2d) or (n, 2, d) float64 boxes, d 2 or 3: answers its handle
TRIMKIT_EXPORT(trimkit_boxes_new) std::int32_t trimkit_boxes_new(const DoorArrayDescriptor* boxes) {
    return answer([&](DoorReply& reply) {
        const DoorBoxQueries tree_boxes = read_box_queries(boxes, 0, "boxes");
        add_object(reply, std::make_unique<trimkit::BoxTree>(tree_boxes.data, tree_boxes.layout.count,
                                                             tree_boxes.layout.dimension));
    });
}

// The box around every box: (2, d) float64, +inf then -inf with none
TRIMKIT_EXPORT(trimkit_boxes_bounds) std::int32_t trimkit_boxes_bounds(DoorHandle handle) {
    return answer([&](DoorReply& reply) {
        const trimkit::BoxTree& tree = object_of<trimkit::BoxTree>(handle, "Boxes");
        reply.add(tree.bounds(), {2, tree.dimension()});
    });
}

// Every box as given: (n, 2, d) float64
TRIMKIT_EXPORT(trimkit_boxes_boxes) std::int32_t trimkit_boxes_boxes(DoorHandle handle) {
    return answer([&](DoorReply& reply) {
        const trimkit::BoxTree& tree = object_of<trimkit::BoxTree>(handle, "Boxes");
        reply.add_rows(tree.boxes(), {2, tree.dimension()});
    });
}

// Every box overlapping each query, touching included: one query, (2d,) or
// (2, d), answers its sorted boxes (n,) int64, and many, (q, 2d) or
// (q, 2, d), their [query, box] rows (k, 2) int64
TRIMKIT_EXPORT(trimkit_boxes_intersection)
std::int32_t trimkit_boxes_intersection(DoorHandle handle, const DoorArrayDescriptor* queries) {
    return answer([&](DoorReply& reply) {
        const trimkit::BoxTree& tree = object_of<trimkit::BoxTree>(handle, "Boxes");
        const DoorBoxQueries asked = read_box_queries(queries, tree.dimension(), "queries");
        std::vector<trimkit::Unset<std::int64_t>> hits =
            tree.intersection(asked.data, asked.layout.count, asked.layout.one, NEVER_STOP);
        if (asked.layout.one) {
            const std::size_t count = hits.size();
            reply.add(std::move(hits), {count});
        } else {
            reply.add_rows(std::move(hits), {2});
        }
    });
}

// The `maximum_hits` (at least 1) nearest boxes to each query, by distance
// then box: hits as `trimkit_boxes_intersection` answers them, then each
// one's distance (k,) float64
TRIMKIT_EXPORT(trimkit_boxes_nearest)
std::int32_t trimkit_boxes_nearest(DoorHandle handle, const DoorArrayDescriptor* queries, std::uint32_t maximum_hits) {
    return answer([&](DoorReply& reply) {
        if (maximum_hits < 1) {
            refuse("maximum_hits must be at least 1");
        }
        const trimkit::BoxTree& tree = object_of<trimkit::BoxTree>(handle, "Boxes");
        const DoorBoxQueries asked = read_box_queries(queries, tree.dimension(), "queries");
        std::vector<trimkit::Unset<std::int64_t>> hits;
        std::vector<trimkit::Unset<double>> distances;
        tree.nearest(asked.data, asked.layout.count, asked.layout.one, maximum_hits, NEVER_STOP, &hits, &distances);
        const std::size_t rows = distances.size();
        if (asked.layout.one) {
            reply.add(std::move(hits), {rows});
        } else {
            reply.add_rows(std::move(hits), {2});
        }
        reply.add(std::move(distances), {rows});
    });
}

// -- triangulate ---------------------------------------------------------------------

// A polygon, an (n, 2) float64 exterior and `interior_count` (n, 2) float64
// interiors, filled by `engine` (a TriangulateEngine: 0 earcut, 1 CDT).
// Answers vertices (v, 2) float64 and faces (f, 3) int64
TRIMKIT_EXPORT(trimkit_triangulate)
std::int32_t trimkit_triangulate(const DoorArrayDescriptor* exterior, const DoorArrayDescriptor* interiors,
                                 std::uint32_t interior_count, std::int32_t engine) {
    return answer([&](DoorReply& reply) {
        if (engine != static_cast<std::int32_t>(trimkit::TriangulateEngine::EARCUT) &&
            engine != static_cast<std::int32_t>(trimkit::TriangulateEngine::CDT)) {
            refuse("engine must be a TriangulateEngine");
        }
        const DoorArray outer = read<double>(exterior, {-1, 2}, "exterior");
        std::vector<trimkit::PolygonRing> rings{{outer.values<double>(), outer.shape[0]}};
        for (std::size_t h = 0; h < interior_count; h++) {
            const std::string name = "interiors[" + std::to_string(h) + "]";
            const DoorArray hole = read<double>(read_given(interiors, name, h), {-1, 2}, name);
            rings.push_back({hole.values<double>(), hole.shape[0]});
        }
        std::vector<double> vertices;
        std::vector<std::uint64_t> faces;
        trimkit::triangulate_polygon(rings, static_cast<trimkit::TriangulateEngine>(engine), &vertices, &faces);
        reply.add_rows(std::move(vertices), {2});
        reply.add_rows<std::int64_t>(std::move(faces), {3});
    });
}

// -- meshoptimizer -------------------------------------------------------------------

// A mesh simplified toward `face_count` faces within `maximum_error`
// (infinity for none), its border locked when `lock_border` isn't 0.
// Answers vertices (v, 3) float64, faces (f, 3) int64 and each vertex's
// source (v,) int64
TRIMKIT_EXPORT(trimkit_simplify)
std::int32_t trimkit_simplify(const DoorArrayDescriptor* vertices, const DoorArrayDescriptor* faces,
                              std::uint32_t face_count, double maximum_error, std::int32_t lock_border) {
    return answer([&](DoorReply& reply) {
        const DoorMesh<std::uint32_t> mesh = read_mesh<std::uint32_t>(vertices, faces);
        std::vector<double> output_vertices;
        std::vector<std::int64_t> output_faces;
        std::vector<std::int64_t> vertex_sources;
        trimkit::simplify_mesh(mesh.vertices, mesh.vertex_count, mesh.faces, face_count, maximum_error,
                               lock_border != 0, &output_vertices, &output_faces, &vertex_sources);
        const std::size_t source_count = vertex_sources.size();
        reply.add_rows(std::move(output_vertices), {3});
        reply.add_rows(std::move(output_faces), {3});
        reply.add(std::move(vertex_sources), {source_count});
    });
}

// -- xatlas --------------------------------------------------------------------------

// A mesh's UV atlas: answers each vertex's source (v,) int64, faces (f, 3)
// int64 and uv (v, 2) float64
TRIMKIT_EXPORT(trimkit_parametrize)
std::int32_t trimkit_parametrize(const DoorArrayDescriptor* vertices, const DoorArrayDescriptor* faces) {
    return answer([&](DoorReply& reply) {
        const DoorMesh<std::uint32_t> mesh = read_mesh<std::uint32_t>(vertices, faces);
        std::vector<std::int64_t> vertex_sources;
        std::vector<std::int64_t> output_faces;
        std::vector<double> uv;
        trimkit::parametrize_mesh(mesh.vertices, mesh.vertex_count, mesh.faces, NEVER_STOP, &vertex_sources,
                                  &output_faces, &uv);
        const std::size_t vertex_count = vertex_sources.size();
        reply.add(std::move(vertex_sources), {vertex_count});
        reply.add_rows(std::move(output_faces), {3});
        reply.add_rows(std::move(uv), {2});
    });
}

// -- vhacd ---------------------------------------------------------------------------

// A mesh's approximate convex decomposition: answers each hull's vertices
// (v, 3) float64 then faces (f, 3) int64, hull after hull
TRIMKIT_EXPORT(trimkit_decompose)
std::int32_t trimkit_decompose(const DoorArrayDescriptor* vertices, const DoorArrayDescriptor* faces,
                               std::int32_t maximum_hulls, std::int32_t maximum_vertices, std::int32_t resolution,
                               double maximum_error) {
    return answer([&](DoorReply& reply) {
        const DoorMesh<std::uint32_t> mesh = read_mesh<std::uint32_t>(vertices, faces);
        std::vector<trimkit::ConvexHullMesh> hulls =
            trimkit::decompose_mesh(mesh.vertices, mesh.vertex_count, mesh.faces, maximum_hulls, maximum_vertices,
                                    resolution, maximum_error, NEVER_STOP);
        for (trimkit::ConvexHullMesh& hull : hulls) {
            reply.add_rows(std::move(hull.vertices), {3});
            reply.add_rows(std::move(hull.faces), {3});
        }
    });
}

// -- glTF compression: draco and meshopt ---------------------------------------------

// One draco primitive from faces (m, 3) int64 and `attribute_count`
// attributes, each (n,) or (n, c<=16) of a glTF component type (int8 to
// float32), with `kinds` (k,) int64, one DracoKind each, quantized to `bits`
// (0 lossless to 24), or each kind's default when negative. Answers the
// buffer, (b,) uint8
TRIMKIT_EXPORT(trimkit_draco_encode)
std::int32_t trimkit_draco_encode(const DoorArrayDescriptor* faces, const DoorArrayDescriptor* attributes,
                                  std::uint32_t attribute_count, const DoorArrayDescriptor* kinds, std::int32_t bits) {
    return answer([&](DoorReply& reply) {
        const DoorArray kind_numbers = read<std::int64_t>(kinds, {-1}, "kinds");
        std::vector<trimkit::DracoAttributeInput> inputs(attribute_count);
        std::vector<trimkit::DracoAttributeShape> shapes(attribute_count);
        for (std::size_t i = 0; i < attribute_count; i++) {
            const std::string name = "attributes[" + std::to_string(i) + "]";
            const DoorArray array = read_given(attributes, name, i);
            if (static_cast<std::size_t>(array.dtype) >= trimkit::DRACO_GLTF_COMPONENTS) {
                refuse(name + " is not a glTF component type");
            }
            if (array.dtype == DoorDtype::FLOAT32) {
                check_values<float>(array, name);
            }
            inputs[i].data = array.data;
            inputs[i].component = static_cast<trimkit::DracoComponent>(array.dtype);
            shapes[i] = {array.ndim, array.ndim >= 1 ? array.shape[0] : 0, array.ndim == 2 ? array.shape[1] : 1};
        }
        const DoorArray face_rows = read<std::int64_t>(faces, {-1, 3}, "faces");
        // the vertices: the first attribute's rows, which every one must have
        std::size_t count = 0;
        const std::optional<std::int64_t> quantization = bits < 0 ? std::nullopt : std::optional<std::int64_t>{bits};
        const std::vector<std::uint32_t> triangles = trimkit::read_draco_encode(
            &inputs, shapes, face_rows.values<std::int64_t>(), face_rows.shape[0], kind_numbers.values<std::int64_t>(),
            kind_numbers.shape[0], quantization, &count);
        std::vector<char> encoded;
        const std::string refusal = door_draco_encode(triangles, count, inputs, quantization.value_or(-1), &encoded);
        if (!refusal.empty()) {
            refuse(refusal);
        }
        const std::size_t size = encoded.size();
        reply.add<std::uint8_t>(std::move(encoded), {size});
    });
}

// One draco buffer, (n,) uint8, decoded: answers faces (m, 3) int64, each
// attribute's unique id (k,) int64, then each attribute's values, (n,) or
// (n, c) of its component type, in the buffer's order
TRIMKIT_EXPORT(trimkit_draco_decode) std::int32_t trimkit_draco_decode(const DoorArrayDescriptor* buffer) {
    return answer([&](DoorReply& reply) {
        const DoorArray bytes = read<std::uint8_t>(buffer, {-1}, "buffer");
        trimkit::DracoDecoded decoded;
        door_draco_decode(bytes.values<std::uint8_t>(), bytes.size, &decoded);
        if (!decoded.refusal.empty()) {
            refuse("buffer can't be decoded: " + decoded.refusal);
        }
        const auto points = static_cast<std::size_t>(decoded.points);
        std::vector<std::int64_t> ids;
        ids.reserve(decoded.attributes.size());
        for (const trimkit::DracoAttributeOutput& attribute : decoded.attributes) {
            ids.push_back(attribute.unique_id);
        }
        const std::size_t attribute_count = ids.size();
        reply.add_rows(std::move(decoded.faces), {3});
        reply.add(std::move(ids), {attribute_count});
        for (trimkit::DracoAttributeOutput& attribute : decoded.attributes) {
            const auto dtype = static_cast<DoorDtype>(attribute.component);
            if (attribute.components == 1) {
                reply.hold(std::move(attribute.values), dtype, {points});
            } else {
                reply.hold(std::move(attribute.values), dtype, {points, attribute.components});
            }
        }
    });
}

// One meshopt buffer, (n,) uint8, decoded as a bufferView of `count`
// elements of `stride` bytes, by `mode` (a MeshoptMode) and `filter` (a
// MeshoptFilter): answers the view, (count, stride) uint8
TRIMKIT_EXPORT(trimkit_meshopt_decode)
std::int32_t trimkit_meshopt_decode(const DoorArrayDescriptor* buffer, std::uint32_t count, std::uint32_t stride,
                                    std::uint32_t mode, std::uint32_t filter) {
    return answer([&](DoorReply& reply) {
        const DoorArray bytes = read<std::uint8_t>(buffer, {-1}, "buffer");
        const trimkit::MeshoptLayout layout{count, stride, mode, filter};
        if (const char* refusal = trimkit::meshopt_layout_refusal(layout)) {
            refuse(std::string("layout can't be decoded: ") + refusal);
        }
        // left unset: a decode that succeeds writes every byte of its view
        std::vector<trimkit::Unset<std::uint8_t>> view(std::size_t{count} * stride);
        if (const char* refusal = trimkit::meshopt_decode_view(bytes.values<std::uint8_t>(), bytes.size, layout,
                                                               trimkit::elements(view))) {
            refuse(std::string("buffer can't be decoded: ") + refusal);
        }
        reply.add(std::move(view), {count, stride});
    });
}

// A bufferView, (count, stride) uint8, encoded by `mode` (a MeshoptMode):
// answers the buffer, (b,) uint8
TRIMKIT_EXPORT(trimkit_meshopt_encode)
std::int32_t trimkit_meshopt_encode(const DoorArrayDescriptor* view, std::uint32_t mode) {
    return answer([&](DoorReply& reply) {
        const DoorArray elements = read<std::uint8_t>(view, {-1, -1}, "view");
        const trimkit::MeshoptLayout layout{static_cast<std::int64_t>(elements.shape[0]),
                                            static_cast<std::int64_t>(elements.shape[1]), mode,
                                            static_cast<std::int64_t>(trimkit::MeshoptFilter::NONE)};
        if (const char* refusal = trimkit::meshopt_layout_refusal(layout)) {
            refuse(std::string("view can't be encoded: ") + refusal);
        }
        std::vector<std::uint8_t> encoded;
        if (const char* refusal = trimkit::meshopt_encode_view(elements.values<std::uint8_t>(), layout, &encoded)) {
            refuse(std::string("view can't be encoded: ") + refusal);
        }
        const std::size_t size = encoded.size();
        reply.add(std::move(encoded), {size});
    });
}

// -- collision -----------------------------------------------------------------------

// A CollisionScene of `count` meshes, (vertices, faces) pairs, with `convex`
// (n,) bool saying which are convex, or none when not given: answers its
// handle
TRIMKIT_EXPORT(trimkit_collision_scene_new)
std::int32_t trimkit_collision_scene_new(const DoorArrayDescriptor* meshes, std::uint32_t count,
                                         const DoorArrayDescriptor* convex) {
    return answer([&](DoorReply& reply) {
        const std::vector<DoorMesh<std::uint32_t>> mesh_list = read_meshes<std::uint32_t>(meshes, count);
        const std::uint8_t* mask = nullptr;
        if (given(convex)) {
            const DoorArray flags = read<bool>(convex, {static_cast<std::int64_t>(count)}, "convex");
            // a bool array's bytes, each tested != 0, never read as bool
            mask = static_cast<const std::uint8_t*>(flags.data);
        }
        std::vector<trimkit::CollisionMeshInput> inputs(mesh_list.size());
        for (std::size_t i = 0; i < mesh_list.size(); i++) {
            inputs[i] = {mesh_list[i].vertices, mesh_list[i].vertex_count, mesh_list[i].faces.data(),
                         mesh_list[i].faces.size() / 3, mask != nullptr && mask[i] != 0};
        }
        add_object(reply, std::make_unique<trimkit::CollisionMeshes>(inputs));
    });
}

namespace {

// A query's rigid instances, and the pairs it names, (p, 2) int64, or every
// pair when not given, copied for the unit to check the copy
struct DoorCollisionQuery {
    trimkit::Instances instances;
    std::optional<std::vector<std::int64_t>> pairs;
};

DoorCollisionQuery read_collision_query(const trimkit::CollisionMeshes& meshes,
                                        const DoorArrayDescriptor* instance_matrices,
                                        const DoorArrayDescriptor* instance_index, const DoorArrayDescriptor* pairs) {
    DoorCollisionQuery query;
    query.instances = trimkit::read_instances(view_instances(instance_matrices, instance_index), meshes.size(),
                                              /*rigid=*/true);
    if (given(pairs)) {
        const DoorArray rows = read<std::int64_t>(pairs, {-1, 2}, "pairs");
        query.pairs.emplace(rows.values<std::int64_t>(), rows.values<std::int64_t>() + rows.size);
    }
    return query;
}

// what a query found, one row each: pairs (k, 2) int64, faces (k, 2) int64,
// distances (k,) float64, points (k, 2, 3) float64 and normals (k, 3)
// float64, as Python's CollisionResult holds them
void add_collision_rows(DoorReply& reply, const std::vector<trimkit::Unset<trimkit::CollisionRow>>& rows) {
    trimkit::CollisionColumns columns = trimkit::collision_columns(rows);
    reply.add_rows(std::move(columns.pairs), {2});
    reply.add_rows(std::move(columns.faces), {2});
    reply.add(std::move(columns.distances), {rows.size()});
    reply.add_rows(std::move(columns.points), {2, 3});
    reply.add_rows(std::move(columns.normals), {3});
}

}  // namespace

// The box each instance is culled by: (k, 2, 3) float64
TRIMKIT_EXPORT(trimkit_collision_scene_boxes)
std::int32_t trimkit_collision_scene_boxes(DoorHandle handle, const DoorArrayDescriptor* instance_matrices,
                                           const DoorArrayDescriptor* instance_index) {
    return answer([&](DoorReply& reply) {
        const trimkit::CollisionMeshes& meshes = object_of<trimkit::CollisionMeshes>(handle, "CollisionScene");
        const DoorCollisionQuery query = read_collision_query(meshes, instance_matrices, instance_index, nullptr);
        reply.add_rows(meshes.boxes(query.instances), {2, 3});
    });
}

// The instance pairs that touch within `margin`: their pairs (k, 2) int64,
// or with `return_distance` not 0 up to `maximum_contacts` contacts a pair as
// `trimkit_collision_scene_distances` answers them
TRIMKIT_EXPORT(trimkit_collision_scene_collides)
std::int32_t trimkit_collision_scene_collides(DoorHandle handle, const DoorArrayDescriptor* instance_matrices,
                                              const DoorArrayDescriptor* instance_index,
                                              const DoorArrayDescriptor* pairs, double margin,
                                              std::int32_t return_distance, std::int32_t maximum_contacts) {
    return answer([&](DoorReply& reply) {
        const trimkit::CollisionMeshes& meshes = object_of<trimkit::CollisionMeshes>(handle, "CollisionScene");
        const DoorCollisionQuery query = read_collision_query(meshes, instance_matrices, instance_index, pairs);
        std::vector<trimkit::Unset<std::int64_t>> touching;
        std::vector<trimkit::Unset<trimkit::CollisionRow>> contacts;
        meshes.collides(query.instances, query.pairs, margin, maximum_contacts, NEVER_STOP, &touching,
                        return_distance != 0 ? &contacts : nullptr);
        if (return_distance != 0) {
            add_collision_rows(reply, contacts);
        } else {
            reply.add_rows(std::move(touching), {2});
        }
    });
}

// Each instance pair's signed distance, up to `upper_bound`: pairs (k, 2)
// int64, faces (k, 2) int64, distances (k,) float64, witness points
// (k, 2, 3) float64 and normals (k, 3) float64
TRIMKIT_EXPORT(trimkit_collision_scene_distances)
std::int32_t trimkit_collision_scene_distances(DoorHandle handle, const DoorArrayDescriptor* instance_matrices,
                                               const DoorArrayDescriptor* instance_index,
                                               const DoorArrayDescriptor* pairs, double upper_bound) {
    return answer([&](DoorReply& reply) {
        const trimkit::CollisionMeshes& meshes = object_of<trimkit::CollisionMeshes>(handle, "CollisionScene");
        const DoorCollisionQuery query = read_collision_query(meshes, instance_matrices, instance_index, pairs);
        add_collision_rows(reply, meshes.distances(query.instances, query.pairs, upper_bound, NEVER_STOP));
    });
}
