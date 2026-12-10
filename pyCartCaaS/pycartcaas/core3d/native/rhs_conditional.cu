// Convert a checked single-stream private RHS capture into an IF graph.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
void check(CUresult result) {
    if (result != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(result, &message);
        throw std::runtime_error(message ? message : "CUDA driver error");
    }
}
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
__global__ void choose(cudaGraphConditionalHandle handle, const double* whole,
                       unsigned long long* counts) {
    const bool busy = *whole != 1.0;
    if (counts) atomicAdd(counts + unsigned(busy), 1ull);
    cudaGraphSetConditional(handle, busy);
}
struct Plan {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    std::vector<std::pair<CUgraphNode, CUgraphNode>> correspondence;
    ~Plan() {
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
    }
};
std::vector<CUgraphNode> kernel_chain(CUgraph graph, size_t expected) {
    size_t count = 0, roots = 0;
    check(cuGraphGetNodes(graph, nullptr, &count));
    check(cuGraphGetRootNodes(graph, nullptr, &roots));
    require(count && roots == 1, "expected a nonempty single-stream graph");
    CUgraphNode node;
    check(cuGraphGetRootNodes(graph, &node, &roots));
    std::vector<CUgraphNode> kernels;
    size_t visited = 0;
    for (;;) {
        require(++visited <= count, "cycle in captured graph");
        CUgraphNodeType type;
        check(cuGraphNodeGetType(node, &type));
        if (type == CU_GRAPH_NODE_TYPE_KERNEL) kernels.push_back(node);
        else require(type == CU_GRAPH_NODE_TYPE_EMPTY, "unobserved device operation in captured graph");
        size_t children = 0;
        check(cuGraphNodeGetDependentNodes(node, nullptr, nullptr, &children));
        if (!children) break;
        require(children == 1, "multiple paths in captured graph");
        check(cuGraphNodeGetDependentNodes(node, &node, nullptr, &children));
    }
    require(count == visited && kernels.size() == expected, "bounds of observed capture differ");
    return kernels;
}
void copy_kernel(cudaGraph_t graph, cudaGraphNode_t& last, CUgraphNode original) {
    CUDA_KERNEL_NODE_PARAMS params{};
    check(cuGraphKernelNodeGetParams(original, &params));
    require(params.func != nullptr, "cannot preserve captured kernel function");
    CUgraphNode next;
    check(cuGraphAddKernelNode(&next, graph, last ? &last : nullptr, unsigned(last != nullptr), &params));
    check(cuGraphKernelNodeCopyAttributes(next, original));
    last = next;
}
}

extern "C" void* pcc_conditional_make(uintptr_t raw, size_t count, size_t first, size_t stop,
                                      const double* whole, unsigned long long* counts,
                                      char* error, size_t length) {
    try {
        require(first < stop && stop < count && whole, "invalid conditional body or predicate");
        auto nodes = kernel_chain(reinterpret_cast<CUgraph>(raw), count);
        auto plan = std::make_unique<Plan>();
        check(cudaGraphCreate(&plan->graph, 0));
        cudaGraphNode_t last = nullptr;
        auto append = [&](cudaGraph_t graph, cudaGraphNode_t& tail, CUgraphNode original) {
            copy_kernel(graph, tail, original);
            plan->correspondence.emplace_back(original, tail);
        };
        for (size_t i=0; i<first; ++i) append(plan->graph, last, nodes[i]);
        cudaGraphConditionalHandle handle;
        check(cudaGraphConditionalHandleCreate(&handle, plan->graph));
        cudaKernelNodeParams choose_params{};
        choose_params.func = reinterpret_cast<void*>(choose);
        choose_params.gridDim = dim3(1);
        choose_params.blockDim = dim3(1);
        void* args[] = {&handle, &whole, &counts};
        choose_params.kernelParams = args;
        cudaGraphNode_t selector;
        check(cudaGraphAddKernelNode(&selector, plan->graph, last ? &last : nullptr,
                                     unsigned(last != nullptr), &choose_params));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = handle;
        params.conditional.type = cudaGraphCondTypeIf;
        params.conditional.size = 1;
        check(cudaGraphAddNode(&last, plan->graph, &selector, nullptr, 1, &params));
        cudaGraphNode_t child_last = nullptr;
        for (size_t i=first; i<stop; ++i)
            append(params.conditional.phGraph_out[0], child_last, nodes[i]);
        for (size_t i=stop; i<count; ++i) append(plan->graph, last, nodes[i]);
        check(cudaGraphInstantiate(&plan->executable, plan->graph, 0));
        return plan.release();
    } catch (const std::exception& exc) {
        std::snprintf(error, length, "%s", exc.what());
        return nullptr;
    }
}
extern "C" int pcc_conditional_launch(void* ptr, uintptr_t stream) {
    return int(cudaGraphLaunch(static_cast<Plan*>(ptr)->executable, reinterpret_cast<cudaStream_t>(stream)));
}
extern "C" void pcc_conditional_free(void* ptr) { delete static_cast<Plan*>(ptr); }

extern "C" uintptr_t pcc_conditional_nodes(const void* ptr, uintptr_t* original,
                                           uintptr_t* relocated, size_t n) {
    const auto& plan = *static_cast<const Plan*>(ptr);
    if (plan.correspondence.size() != n) return 0;
    for (size_t i=0; i<n; ++i) {
        original[i] = reinterpret_cast<uintptr_t>(plan.correspondence[i].first);
        relocated[i] = reinterpret_cast<uintptr_t>(plan.correspondence[i].second);
    }
    return reinterpret_cast<uintptr_t>(plan.executable);
}
extern "C" int pcc_conditional_update(void* ptr, char* error, size_t length) {
    auto& plan = *static_cast<Plan*>(ptr);
    cudaGraphExecUpdateResultInfo info{};
    auto code = cudaGraphExecUpdate(plan.executable, plan.graph, &info);
    if (code == cudaSuccess && info.result == cudaGraphExecUpdateSuccess) return 0;
    std::snprintf(error, length, "%s, graph update %d", cudaGetErrorString(code), int(info.result));
    return -1;
}
