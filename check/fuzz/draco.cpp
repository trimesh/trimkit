// Any bytes decode as `trimkit.exchange.draco_decode` does, by the same call
// (src/sandbox/sandbox.cpp): draco in the sandbox's guest, its memory from the
// allocation door. Refused, or faces that index real points and attributes of
// exactly one tightly packed row a point, each id once. A crash in the guest,
// RuntimeError to a caller, is a draco bug to patch, and fails here as an
// exception nothing catches. A decode's reply (draco.hpp) reads back
// to exactly the decode, and any bytes read as a reply, the input itself or
// that reply with a byte changed, are refused or read as a mesh the decoder
// could have sent: the host's reading (src/sandbox/draco.hpp), against a guest a
// buffer has taken over. A buffer of a few bytes can ask for any amount of
// memory: past what the door has (TRIMKIT_MEMORY_LIMIT here), it is
// std::bad_alloc, a caller's MemoryError, and a correct answer.
#include "../../src/trimkit.hpp"

#include <cstddef>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <vector>

namespace {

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
        if (a.component == trimkit::DracoComponent::BOOL) {
            for (const std::uint8_t value : a.values) {
                if (value > 1) {
                    return false;
                }
            }
        }
    }
    return !trimkit::draco_ids_repeat(decoded.attributes);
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

// any bytes read as a reply: refused as malformed, or a mesh (or a refusal) a decoder could send
void read_hostile(const std::uint8_t* data, std::size_t size) {
    trimkit::ReplyReader reply{"draco", data, size};
    trimkit::DracoDecoded decoded;
    try {
        trimkit::read_draco_reply(&reply, &decoded);
    } catch (const std::runtime_error&) {
        return;
    }
    if (decoded.refusal.empty() ? !is_mesh(decoded) : decoded.refusal.size() > trimkit::REPLY_MESSAGE_LIMIT) {
        __builtin_trap();
    }
}

// a decode checked, its reply too
void decode(const std::uint8_t* data, std::size_t size) {
    trimkit::DracoDecoded decoded;
    trimkit::sandbox_draco_decode(data, size, &decoded);
    if (!decoded.refusal.empty()) {
        return;
    }
    if (!is_mesh(decoded)) {
        __builtin_trap();
    }
    // what the guest sends reads back exactly, and changed, is still checked
    std::vector<std::uint8_t> reply;
    trimkit::ReplyWriter writer{&reply};
    trimkit::draco_write_reply(&writer, decoded);
    trimkit::ReplyReader reader{"draco", reply.data(), reply.size()};
    trimkit::DracoDecoded back;
    trimkit::read_draco_reply(&reader, &back);
    if (!same(back, decoded) || reader.at != reader.size || writer.size != reply.size()) {
        __builtin_trap();
    }
    if (size > 0 && !reply.empty()) {
        reply[data[0] % reply.size()] ^= static_cast<std::uint8_t>(size > 1 ? data[1] | 1 : 1);
        read_hostile(reply.data(), reply.size());
    }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    read_hostile(data, size);
    try {
        decode(data, size);
    } catch (const std::bad_alloc&) {
        return 0;  // more memory than there is: refused
    }
    return 0;
}
