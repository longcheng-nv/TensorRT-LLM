// Patch only kernel argument words proven to follow the same, disjoint
// tensor role and byte offset in two otherwise identical native captures.
#include <cuda.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern char** environ;

namespace {
using Words = std::vector<uint64_t>;
void check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(message ? message : "CUDA driver error");
    }
}
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
struct Site { size_t argument, byte, role; uint64_t offset; };
struct Kernel {
    CUgraphNode id{};
    CUDA_KERNEL_NODE_PARAMS params{};
    std::vector<std::vector<unsigned char>> storage;
    std::vector<void*> argv;
    std::vector<Site> sites;
};
struct Plan {
    std::vector<Kernel> kernels;
    Words source, sizes, hits;
    size_t nodes{};
    std::vector<std::string> environment;
};

bool operator_setting(const char* entry) {
    return std::strncmp(entry,"PCC_CUTE_",9)==0 || std::strncmp(entry,"PCC_PREPARE_",12)==0;
}
bool same_environment(const std::vector<std::string>& previous) {
    size_t index = 0;
    for (char** it = environ; *it; ++it) {
        if (!operator_setting(*it)) continue;
        if (index == previous.size() || previous[index] != *it) return false;
        ++index;
    }
    return index == previous.size();
}

std::vector<CUgraphNode> linear_nodes(CUgraph graph) {
    size_t count = 0, roots = 0;
    check(cuGraphGetNodes(graph, nullptr, &count));
    check(cuGraphGetRootNodes(graph, nullptr, &roots));
    require(count && roots == 1, "need a nonempty single-stream capture");
    CUgraphNode current;
    check(cuGraphGetRootNodes(graph, &current, &roots));
    std::vector<CUgraphNode> nodes;
    while (nodes.size() < count) {
        nodes.push_back(current);
        size_t children = 0;
        check(cuGraphNodeGetDependentNodes(current, nullptr, nullptr, &children));
        if (!children) break;
        require(children == 1, "a branching graph needs a separate binding proof");
        check(cuGraphNodeGetDependentNodes(current, &current, nullptr, &children));
    }
    require(nodes.size() == count, "graph nodes do not form a single chain");
    return nodes;
}

Kernel inspect(CUgraphNode node) {
    Kernel out;
    out.id = node;
    check(cuGraphKernelNodeGetParams(node, &out.params));
    require(out.params.func != nullptr, "kernel function unavailable");
    size_t count = 0;
    check(cuFuncGetParamCount(out.params.func, &count));
    const unsigned char* packed = nullptr;
    size_t packed_size = 0;
    if (!out.params.kernelParams && out.params.extra) {
        void** args = out.params.extra;
        while (*args && *args != CU_LAUNCH_PARAM_END) {
            void* key = *args++;
            void* value = *args++;
            if (key == CU_LAUNCH_PARAM_BUFFER_POINTER)
                packed = static_cast<const unsigned char*>(value);
            else if (key == CU_LAUNCH_PARAM_BUFFER_SIZE)
                packed_size = *static_cast<size_t*>(value);
            else
                throw std::runtime_error("unknown packed kernel parameter entry");
        }
    }
    require(!count || out.params.kernelParams || packed, "kernel arguments unavailable");
    for (size_t i = 0; i < count; ++i) {
        size_t offset, size;
        check(cuFuncGetParamInfo(out.params.func, i, &offset, &size));
        require(size > 0 && size <= 65536, "unexpected kernel parameter size");
        const unsigned char* src;
        if (out.params.kernelParams) src = static_cast<const unsigned char*>(out.params.kernelParams[i]);
        else {
            require(offset <= packed_size && size <= packed_size - offset, "malformed kernel parameter span");
            src = packed + offset;
        }
        out.storage.emplace_back(src, src + size);
    }
    return out;
}

int role(uint64_t ptr, const Words& start, const Words& sizes) {
    for (size_t i = 0; i < start.size(); ++i)
        if (start[i] && ptr >= start[i] && ptr - start[i] < sizes[i]) return static_cast<int>(i);
    return -1;
}

void ranges(const Words& starts, const Words& sizes) {
    for (size_t i = 0; i < starts.size(); ++i) {
        require(starts[i] && sizes[i] && starts[i] + sizes[i] > starts[i], "empty/wrapping dynamic role");
        for (size_t j = 0; j < i; ++j)
            require(starts[i] >= starts[j] + sizes[j] || starts[j] >= starts[i] + sizes[i], "aliased graph roles");
    }
}

void establish(Plan& p, CUgraph a, CUgraph b, const Words& second) {
    auto lhs = linear_nodes(a), rhs = linear_nodes(b);
    require(lhs.size() == rhs.size(), "capture node counts differ");
    ranges(p.source, p.sizes); ranges(second,p.sizes);
    for (size_t i = 0; i < second.size(); ++i)
        for (size_t j = 0; j < p.source.size(); ++j)
            require(second[i] >= p.source[j] + p.sizes[j] || p.source[j] >= second[i] + p.sizes[i], "captures share a dynamic input");
    p.nodes = lhs.size();
    for (size_t i = 0; i < lhs.size(); ++i) {
        CUgraphNodeType lt, rt;
        check(cuGraphNodeGetType(lhs[i], &lt)); check(cuGraphNodeGetType(rhs[i], &rt));
        require(lt == rt, "capture node types differ");
        if (lt == CU_GRAPH_NODE_TYPE_EMPTY) continue;
        require(lt == CU_GRAPH_NODE_TYPE_KERNEL, "capture includes an unverified non-kernel node");
        Kernel x = inspect(lhs[i]), y = inspect(rhs[i]);
        require(x.params.func == y.params.func && x.storage.size() == y.storage.size() &&
                x.params.gridDimX == y.params.gridDimX && x.params.gridDimY == y.params.gridDimY &&
                x.params.gridDimZ == y.params.gridDimZ && x.params.blockDimX == y.params.blockDimX &&
                x.params.blockDimY == y.params.blockDimY && x.params.blockDimZ == y.params.blockDimZ &&
                x.params.sharedMemBytes == y.params.sharedMemBytes, "capture kernel launch shapes differ");
        for (size_t j = 0; j < x.storage.size(); ++j) {
            require(x.storage[j].size() == y.storage[j].size(), "kernel ABI differs");
            for (size_t k = 0; k + 8 <= x.storage[j].size(); k += 8) {
                uint64_t aa, bb;
                std::memcpy(&aa,x.storage[j].data()+k,8); std::memcpy(&bb,y.storage[j].data()+k,8);
                const int ra = role(aa,p.source,p.sizes), rb = role(bb,second,p.sizes);
                require(ra == rb, "dynamic pointer role missing or ambiguous in second capture");
                if (ra >= 0) {
                    require(aa-p.source[ra] == bb-second[rb], "dynamic pointer geometry differs");
                    x.sites.push_back({j,k,static_cast<size_t>(ra),aa-p.source[ra]});
                    ++p.hits[ra];
                }
            }
        }
        if (!x.sites.empty()) p.kernels.push_back(std::move(x));
    }
    for (auto n : p.hits) require(n > 0, "a declared dynamic tensor was never bound");
    for (auto& kernel : p.kernels) {
        for (auto& arg : kernel.storage) kernel.argv.push_back(arg.data());
        kernel.params.kernelParams = kernel.argv.data();
        kernel.params.extra = nullptr;
    }
}
}

extern "C" void* graph_roles_make(uint64_t first_graph, uint64_t second_graph, const uint64_t* first,
        const uint64_t* second, const uint64_t* sizes, size_t count, uint64_t* stats, char* err, size_t capacity) {
    try {
        auto plan = std::make_unique<Plan>();
        for (char** it = environ; *it; ++it)
            if (operator_setting(*it)) plan->environment.emplace_back(*it);
        plan->source = Words(first, first+count); plan->sizes = Words(sizes,sizes+count); plan->hits.resize(count);
        establish(*plan,reinterpret_cast<CUgraph>(first_graph),reinterpret_cast<CUgraph>(second_graph),Words(second,second+count));
        stats[0] = plan->nodes; stats[1] = plan->kernels.size();
        for (size_t i = 0; i < count; ++i) stats[2+i] = plan->hits[i];
        return plan.release();
    } catch (const std::exception& e) { std::snprintf(err,capacity,"%s",e.what()); return nullptr; }
}
static int apply_roles(void* opaque, uint64_t exec, const uint64_t* addresses, size_t count,
                       const uint64_t* source_nodes, const uint64_t* mapped_nodes, size_t node_count,
                       bool definition, char* err, size_t capacity) {
    try {
        auto& p = *static_cast<Plan*>(opaque);
        if (!same_environment(p.environment)) return 2;
        require(count == p.sizes.size(), "binding count changed");
        Words next(addresses,addresses+count); ranges(next,p.sizes);
        for (size_t i = 0; i < count; ++i)
            require((next[i]&15) == (p.source[i]&15), "kernel pointer alignment changed");
        for (auto& kernel : p.kernels) {
            for (auto site : kernel.sites) {
                const uint64_t address = next[site.role] + site.offset;
                std::memcpy(kernel.storage[site.argument].data()+site.byte,&address,8);
            }
            CUgraphNode selected = kernel.id;
            if (source_nodes) {
                size_t index = 0;
                while (index < node_count && source_nodes[index] != reinterpret_cast<uint64_t>(selected)) ++index;
                require(index < node_count && mapped_nodes[index], "unbound conditional graph operand");
                selected = reinterpret_cast<CUgraphNode>(mapped_nodes[index]);
            }
            if (definition) check(cuGraphKernelNodeSetParams(selected, &kernel.params));
            else check(cuGraphExecKernelNodeSetParams(reinterpret_cast<CUgraphExec>(exec), selected, &kernel.params));
        }
        return 0;
    } catch (const std::exception& e) { std::snprintf(err,capacity,"%s",e.what()); return -1; }
}
extern "C" int graph_roles_apply(void* opaque, uint64_t exec, const uint64_t* addresses, size_t count,
                                  char* err, size_t capacity) {
    return apply_roles(opaque,exec,addresses,count,nullptr,nullptr,0,false,err,capacity);
}
extern "C" int graph_roles_apply_mapped(void* opaque, uint64_t exec, const uint64_t* addresses, size_t count,
        const uint64_t* source_nodes, const uint64_t* mapped_nodes, size_t node_count, int definition,
        char* err, size_t capacity) {
    if (!source_nodes || !mapped_nodes || !node_count) return -1;
    return apply_roles(opaque,exec,addresses,count,source_nodes,mapped_nodes,node_count,definition!=0,err,capacity);
}
extern "C" void graph_roles_free(void* plan) { delete static_cast<Plan*>(plan); }

// These ranges exist only while recording the second, uninstantiated graph.
// The driver reserves unique address space; no allocation is mapped or launched.
extern "C" uint64_t graph_roles_reserve(uint64_t bytes, char* err, size_t capacity) {
    try {
        CUdeviceptr address{};
        check(cuMemAddressReserve(&address, bytes, 0, 0, 0));
        return address;
    } catch (const std::exception& e) { std::snprintf(err,capacity,"%s",e.what()); return 0; }
}
extern "C" int graph_roles_release(uint64_t address,uint64_t bytes,char* err,size_t capacity) {
    try { check(cuMemAddressFree(address,bytes)); return 0; }
    catch (const std::exception& e) { std::snprintf(err,capacity,"%s",e.what()); return -1; }
}
