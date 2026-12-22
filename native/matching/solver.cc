// Compile the solver together to share header parsing and enable inlining.
// search_graph.cc has a conflicting convert_rule helper, so build it separately.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include "pymatching/sparse_blossom/driver/mwpm_decoding.cc"
#include "pymatching/sparse_blossom/flooder/graph.cc"
#include "pymatching/sparse_blossom/flooder/detector_node.cc"
#include "pymatching/sparse_blossom/flooder_matcher_interop/compressed_edge.cc"
#include "pymatching/sparse_blossom/flooder/graph_fill_region.cc"
#include "pymatching/sparse_blossom/flooder/match.cc"
#include "pymatching/sparse_blossom/flooder/graph_flooder.cc"
#include "pymatching/sparse_blossom/matcher/alternating_tree.cc"
#include "pymatching/sparse_blossom/matcher/mwpm.cc"
#include "pymatching/sparse_blossom/flooder_matcher_interop/region_edge.cc"
#include "pymatching/sparse_blossom/flooder_matcher_interop/mwpm_event.cc"
#include "pymatching/sparse_blossom/tracker/flood_check_event.cc"
#include "pymatching/sparse_blossom/search/search_detector_node.cc"
#include "pymatching/sparse_blossom/search/search_flooder.cc"
#include "pymatching/sparse_blossom/driver/user_graph.cc"
#include "pymatching/rand/rand_gen.cc"
#include "stim/dem/dem_instruction.cc"
#include "stim/dem/detector_error_model.cc"
#include "stim/util_bot/arg_parse.cc"
#include "stim/circuit/dem_helpers.cc"
