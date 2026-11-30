// Replaces the header draco's CMake generates: we compile draco's sources
// directly, so this is the whole feature set, a triangle mesh codec for glTF.
// No backwards compatibility: glTF's KHR_draco_mesh_compression is bitstream
// 2.2, and older streams' decoders (the predictive edgebreaker, two
// prediction schemes) would be code no glTF file reaches.
#ifndef DRACO_FEATURES_H_
#define DRACO_FEATURES_H_

#define DRACO_MESH_COMPRESSION_SUPPORTED
#define DRACO_NORMAL_ENCODING_SUPPORTED
#define DRACO_STANDARD_EDGEBREAKER_SUPPORTED

#endif  // DRACO_FEATURES_H_
