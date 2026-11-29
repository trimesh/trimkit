// Any bytes decode as `trimkit.exchange.draco_decode` does (src/sandbox/draco.cpp):
// refused, or faces that index real points and attributes of exactly one
// tightly packed row a point, each id once, read only from values the buffer
// holds (ASan sees any other read). A decode's reply (trimkit.hpp) reads back
// to exactly the decode, and any bytes read as a reply, the input itself or
// that reply with a byte changed, are refused or read as a mesh the decoder
// could have sent: the host's reading (src/sandbox/draco.hpp), against a guest a
// buffer has taken over. Draco asking for absurd amounts of memory is a decompression bomb,
// not a bug (a valid buffer of a few bytes can decode to millions of faces,
// and draco_decode has no size limit, as its docstring says), so `uv run
// scripts fuzz` runs this with out-of-memory reports ignored.
#include "../../src/trimkit.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

// a reply written to memory, and read back from it
void append(void* context, const void* data, std::size_t size) {
    auto* bytes = static_cast<std::vector<std::uint8_t>*>(context);
    const auto* from = static_cast<const std::uint8_t*>(data);
    bytes->insert(bytes->end(), from, from + size);
}
struct Remaining {
    const std::uint8_t* data;
    std::size_t size;
};
// a reply that ends before its items do
struct Ended {};
void take(void* context, void* data, std::size_t size) {
    auto* left = static_cast<Remaining*>(context);
    if (size > left->size) {
        throw Ended{};
    }
    if (size == 0) {
        return;  // an empty vector's data may be null, which memcpy may not be given
    }
    std::memcpy(data, left->data, size);
    left->data += size;
    left->size -= size;
}

// whether `decoded` is a mesh as draco_decode_mesh makes one
bool is_mesh(const trimkit::DracoDecoded& decoded) {
    if (decoded.faces.size() % 3 != 0) {
        return false;
    }
    for (const std::int64_t index : decoded.faces) {
        if (index < 0 || static_cast<std::uint64_t>(index) >= decoded.points) {
            return false;
        }
    }
    for (std::size_t w = 0; w < decoded.attributes.size(); w++) {
        const trimkit::DracoAttributeOutput& a = decoded.attributes[w];
        if (a.components == 0 || a.components > 255 ||
            a.values.size() !=
                decoded.points * a.components * trimkit::DRACO_COMPONENT_BYTES[static_cast<std::size_t>(a.component)]) {
            return false;
        }
        for (std::size_t v = 0; v < w; v++) {
            if (decoded.attributes[v].unique_id == a.unique_id) {
                return false;
            }
        }
        if (a.component == trimkit::DracoComponent::BOOL) {
            for (const std::uint8_t value : a.values) {
                if (value > 1) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool same(const trimkit::DracoDecoded& a, const trimkit::DracoDecoded& b) {
    if (a.refusal != b.refusal || a.points != b.points || a.faces != b.faces ||
        a.attributes.size() != b.attributes.size()) {
        return false;
    }
    for (std::size_t w = 0; w < a.attributes.size(); w++) {
        const trimkit::DracoAttributeOutput& x = a.attributes[w];
        const trimkit::DracoAttributeOutput& y = b.attributes[w];
        if (x.unique_id != y.unique_id || x.component != y.component || x.components != y.components ||
            x.values != y.values) {
            return false;
        }
    }
    return true;
}

// any bytes read as a reply: refused, ended, or a mesh (or a refusal) a decoder could send
void read_hostile(const std::uint8_t* data, std::size_t size) {
    Remaining left{data, size};
    trimkit::DracoDecoded decoded;
    try {
        trimkit::read_draco_reply({&take, &left}, &decoded);
    } catch (const std::invalid_argument&) {
        return;
    } catch (const Ended&) {
        return;
    }
    if (decoded.refusal.empty() ? !is_mesh(decoded) : decoded.refusal.size() > trimkit::REPLY_MESSAGE_LIMIT) {
        __builtin_trap();
    }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    read_hostile(data, size);
    trimkit::DracoDecoded decoded;
    trimkit::draco_decode_mesh(data, size, &decoded);
    if (!decoded.refusal.empty()) {
        return 0;
    }
    if (!is_mesh(decoded)) {
        __builtin_trap();
    }
    // what the guest sends reads back exactly, and changed, is still checked
    std::vector<std::uint8_t> reply;
    trimkit::draco_write_reply({&append, &reply}, decoded);
    Remaining left{reply.data(), reply.size()};
    trimkit::DracoDecoded back;
    trimkit::read_draco_reply({&take, &left}, &back);
    if (!same(back, decoded) || left.size != 0) {
        __builtin_trap();
    }
    if (size > 0 && !reply.empty()) {
        reply[data[0] % reply.size()] ^= static_cast<std::uint8_t>(size > 1 ? data[1] | 1 : 1);
        read_hostile(reply.data(), reply.size());
    }
    return 0;
}
