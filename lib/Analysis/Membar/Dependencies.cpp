#include "triton/Analysis/Membar/Dependencies.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/Membar/TmemModel.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include <tuple>

namespace mlir::triton::membar {
namespace {

constexpr unsigned carried = 1, reallocated = 2;

void addDemand(MembarDemands &demands, ArrivalMode mode, Demand demand) {
  if (mode == ArrivalMode::Either)
    demands.optional.push_back(demand);
  if (mode != ArrivalMode::Scalar) {
    if (demand.first == SyncKind::RegionBarrier)
      demand.first = SyncKind::WarpBarrier;
    if (demand.path == Path::TMemPublish)
      demand.path = Path::TMemPublishWarp;
  }
  demands.required.push_back(demand);
}

} // namespace

MembarDemands discoverDemands(const MembarCFG<OpModel> &cfg,
                              Allocation &allocation,
                              const MembarFilterFn &sharedFilter) {
  // A transfer from another role or CTA may have no producer in this CFG
  // path. Within one role and CTA the ordinary conflict walk sees both ends.
  bool peerTransfers = false;
  unsigned allJoins = 0;
  for (const auto &node : cfg.nodes) {
    allJoins |= node.effects.shared.threads.joins;
    const auto &tensor = node.effects.tensor;
    if (tensor.nonLocal && tensor.issue != TMemData::Issue::None)
      peerTransfers = true;
  }
  Operation *entry = cfg.nodes.front().op;
  peerTransfers = entry->getParentOfType<gpu::WarpSpecializeOp>() ||
                  (peerTransfers && gpu::lookupNumCTAs(entry) > 1);
  MembarDemands demands;
  for (unsigned source = 0; source < cfg.nodes.size(); ++source) {
    const auto &producer = cfg.nodes[source];
    const OpModel &out = producer.effects;
    const SMemData &shared = out.shared;
    // A backedge or call can change which view the source descriptor selects.
    // Its physical footprint still covers every possible origin.
    auto trackRebind = [&](Edge edge, unsigned, unsigned &rebound) {
      rebound |= cfg.invalidatesIteration(edge, source);
    };
    if (!shared.accesses.empty() || (shared.threads.pending & allJoins)) {
      walkEdges<unsigned>(
          cfg, producer, 0,
          [&](unsigned sink, unsigned rebound,
              bool) -> std::optional<unsigned> {
            const auto &in = cfg.nodes[sink].effects;
            if (shared.threads.pending & in.shared.threads.joins) {
              addDemand(demands, in.arrivalMode,
                        {source, sink, SyncKind::RegionBarrier});
              if (in.arrivalMode == ArrivalMode::Scalar)
                return std::nullopt;
            }
            // A warp rendezvous leaves the producer live for other warps.
            for (const auto &a : shared.accesses)
              for (const auto &b : in.shared.accesses) {
                if (!a.conflicts(b, sharedFilter, allocation, rebound))
                  continue;
                bool warp = a.sameWarp(b, rebound);
                demands.required.push_back(
                    {source, sink,
                     warp ? SyncKind::WarpBarrier : SyncKind::RegionBarrier,
                     rebound ? Path::LoopCarried : Path::Any});
                if (!warp)
                  return std::nullopt;
              }
            return rebound;
          },
          bit(SyncKind::RegionBarrier), trackRebind);
    }

    // The publisher may be in another warp role. Acquire between observing
    // its signal and the first access to potentially shared TMEM on each path.
    if (out.tensor.observesPeer &&
        (peerTransfers || isa<gpu::WarpSpecializeOp>(producer.op)))
      walkEdges(
          cfg, producer, 0u,
          [&](unsigned sink, unsigned, bool) -> std::optional<unsigned> {
            const auto &in = cfg.nodes[sink].effects.tensor;
            if (in.nonLocal) {
              demands.required.push_back({source, sink, SyncKind::TMemAcquire});
              return std::nullopt;
            }
            return 0;
          },
          bit(SyncKind::TMemAcquire));

    if (auto need = out.tensor.firstAction())
      walkEdges<unsigned>(
          cfg, producer, 0,
          [&](unsigned sink, unsigned rebound,
              bool) -> std::optional<unsigned> {
            const auto &in = cfg.nodes[sink].effects;
            auto dep = out.tensor.observe(in.tensor, rebound);
            if (dep == TMemData::Dependency::Covered)
              return std::nullopt;
            if (dep == TMemData::Dependency::None)
              return rebound;
            Demand demand{source, sink, *need};
            if (dep == TMemData::Dependency::Region) {
              // A notification publishes to its peer. A conflicting TMEM
              // operation must itself acquire after the rendezvous.
              demand.path = in.tensor.accesses.empty() ? Path::TMemPublish
                                                       : Path::TMemHandoff;
            } else if (in.tensor.boundary == TMemData::Boundary::Publish &&
                       out.tensor.nonLocal) {
              demand.path = Path::TMemRelease;
            }
            addDemand(demands, in.arrivalMode, demand);
            return rebound;
          },
          // Neither a wait nor a release alone covers a cross-warp handoff.
          0, trackRebind);
  }
  coalesceDemands(demands.required);
  coalesceDemands(demands.optional);
  return demands;
}

namespace {

// Publish peer-visible counters independently of storage reuse. Solving
// both sets of demands together lets a strong barrier cover both.
void discoverInitDemands(const MembarCFG<OpModel> &cfg, unsigned source,
                         ArrayRef<const BufferRegionFootprint *> peers,
                         SmallVectorImpl<Demand> &demands) {
  const auto &init = cfg.nodes[source];
  const auto &out = init.effects.shared;
  auto *slot = out.accesses.front().footprint;
  if (llvm::none_of(peers, [&](const auto *peer) {
        return mayOverlap(slot, peer, BufferRegionView::sameAllocation);
      }))
    return;
  walkEdges(
      cfg, init, 0u,
      [&](unsigned sink, unsigned state, bool) -> std::optional<unsigned> {
        const auto &in = cfg.nodes[sink].effects.shared;
        unsigned join = out.threads.pending & in.threads.joins;
        bool shadow = (join & ThreadEffects::ShadowInit) &&
                      mayOverlap(slot, in.shadowCounter,
                                 BufferRegionView::sameAllocation);
        if (shadow || (join & ThreadEffects::PeerInit))
          demands.push_back({source, sink,
                             shadow || init.body
                                 ? SyncKind::ClusterBarrier
                                 : SyncKind::ClusterFenceMbarInit});
        return state;
      },
      bit(SyncKind::ClusterBarrier));
}

// Order conflicting peer accesses across allocation lifetimes and before
// CTA exit. A wait moves the start of the demand on its path.
void discoverReuseDemands(const MembarCFG<OpModel> &cfg, unsigned source,
                          const SMemAccess &access,
                          SmallVectorImpl<Demand> &demands) {
  // A strong cluster barrier orders synchronous accesses, including scratch.
  // An outstanding asynchronous access can complete at a later wait and
  // require another barrier before a peer reuses the storage.
  bool trackWait = access.completion != SMemAccess::Completion::Synchronous;
  // Track each allocation separately across backedges. A zero frame
  // denotes multiple possible views or unknown storage.
  llvm::SmallDenseMap<Operation *, unsigned> frames;
  if (access.footprint)
    for (const auto &view : access.footprint->regionInfo.views) {
      auto [it, inserted] =
          frames.try_emplace(view.allocation, view.allocationFrame);
      if (!inserted)
        it->second = 0;
    }
  if (frames.empty())
    frames[nullptr] = 0;

  using State = std::pair<unsigned, unsigned>; // Last access or wait, flags.
  const unsigned ordered = cfg.nodes.size();
  for (auto [allocation, frame] : frames)
    walkEdges<State>(
        cfg, cfg.nodes[source], {source, 0},
        [&](unsigned sink, State state,
            bool &canExitWorker) -> std::optional<State> {
          auto &[start, flags] = state;
          const auto &node = cfg.nodes[sink];
          auto order = [&] {
            if (start != ordered)
              demands.push_back(
                  {start, sink, SyncKind::ClusterBarrier,
                   flags & carried ? Path::LoopCarried : Path::Any});
            start = ordered;
            flags &= reallocated;
          };
          if (node.next.empty() && access.exitCrossCTA) {
            order();
            return std::nullopt;
          }
          auto reuse = [&](const auto &a, const auto &b) {
            return (flags & reallocated) ||
                   !BufferRegionView::sameAllocation(a, b);
          };
          for (const auto &other : node.effects.shared.accesses) {
            if (!(access.exitCrossCTA || other.entryCrossCTA) ||
                !access.hasStorageHazard(other, reuse, allocation))
              continue;
            order();
            if (!trackWait)
              return std::nullopt;
            // An ambiguous destination can leave this allocation live.
            if (other.footprint) {
              const auto &views = other.footprint->regionInfo.views;
              if (views.size() == 1 && views.begin()->allocationFrame == frame)
                return std::nullopt;
            }
          }
          // A wait can follow a rendezvous. Start ordering in the wait's
          // role and iteration while retaining the original allocation.
          if (trackWait && (node.effects.shared.threads.pending &
                            ThreadEffects::SharedCompletion)) {
            canExitWorker = node.inWorker;
            return State{sink, flags & reallocated};
          }
          return state;
        },
        trackWait ? 0 : bit(SyncKind::ClusterBarrier),
        [&](Edge edge, unsigned fixed, State &state) {
          auto &[start, flags] = state;
          if (fixed & bit(SyncKind::ClusterBarrier)) {
            start = ordered;
            flags &= reallocated;
          }
          if (start != ordered && cfg.invalidatesIteration(edge, start))
            flags |= carried;
          if (cfg.nodes[edge.to].op == allocation)
            flags |= reallocated;
        });
}

// Paired deallocation must follow a cluster phase after the last possible
// TMEM use on each path. Allocation itself runs before the first CFG point.
void discoverTMemExitDemands(MembarCFG<OpModel> &cfg,
                             FunctionOpInterface kernel,
                             SmallVectorImpl<Demand> &demands) {
  if (!isKernel(kernel) || !nvidia_gpu::getModuleTwoCTAs(kernel))
    return;
  unsigned entry = cfg.nodes.size();
  cfg.nodes.push_back(
      {.op = kernel.getOperation(), .next = {{0}}, .insertionPointId = entry});
  walkEdges(cfg, cfg.nodes[entry], entry,
            [&](unsigned id, unsigned last, bool &canExitWorker) {
              const auto &node = cfg.nodes[id];
              bool returns = node.op->hasTrait<OpTrait::ReturnLike>();
              if (returns && !node.body) {
                demands.push_back({last, id, SyncKind::ClusterTMemBarrier});
              } else if (returns || node.effects.mayObserveTMem) {
                // A helper or role can join fewer warps than deallocation
                // requires. Start again at its return.
                last = id;
                canExitWorker = node.inWorker;
              }
              return std::optional(last);
            });
}

} // namespace

SmallVector<Demand> discoverClusterDemands(MembarCFG<OpModel> &cfg) {
  SmallVector<const BufferRegionFootprint *> peerEntries;
  for (const auto &node : cfg.nodes)
    for (const auto &access : node.effects.shared.accesses)
      if (access.entryCrossCTA)
        peerEntries.push_back(access.footprint);

  SmallVector<Demand> demands;
  for (auto [source, producer] : llvm::enumerate(cfg.nodes)) {
    if (producer.effects.shared.threads.pending & ThreadEffects::PeerInit)
      discoverInitDemands(cfg, source, peerEntries, demands);
    for (const auto &access : producer.effects.shared.accesses) {
      if (access.exit == SMemAccess::None ||
          (!access.exitCrossCTA && peerEntries.empty()))
        continue;
      discoverReuseDemands(cfg, source, access, demands);
    }
  }

  // Open helper sites only for conflicts between private operations.
  // ConSan can then summarize CTA-local scratch helpers at their calls.
  auto function = [](const Node<OpModel> &node) {
    return node.op->getParentOfType<FunctionOpInterface>();
  };
  auto kernel = function(cfg.nodes.front());
  DenseSet<FunctionOpInterface> eligible{kernel};
  for (const auto &d : demands)
    if (function(cfg.nodes[d.source]) != kernel)
      eligible.insert(function(cfg.nodes[d.sink]));
  for (auto &node : cfg.nodes)
    if (!eligible.contains(function(node)))
      node.insertionCost = 0;
  discoverTMemExitDemands(cfg, kernel, demands);
  coalesceDemands(demands);
  return demands;
}

namespace {

// Return the base pointer/descriptor for a pure, warp-replicated global read
// whose result resides in registers (or null if op does not qualify).
Value getWarpReplicatedGlobalReadPtr(Operation *op) {
  if (!op || op->getNumResults() != 1 ||
      op->getParentOfType<gpu::WarpScopeOp>() ||
      op->hasTrait<OpTrait::GlobalToLocalCopyTrait>() ||
      isa<AtomicOpInterface>(op))
    return {};

  auto memEffects = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memEffects)
    return {};

  SmallVector<MemoryEffects::EffectInstance> effects;
  memEffects.getEffects(effects);
  Value readPtr;
  for (const auto &effect : effects) {
    auto *resource = effect.getResource();
    if (isa<gpu::SharedMemory>(resource))
      return {};
    if (isa<GlobalMemory>(resource)) {
      if (isa<MemoryEffects::Write>(effect.getEffect()))
        return {};
      if (isa<MemoryEffects::Read>(effect.getEffect())) {
        if (!effect.getValue())
          return {};
        readPtr = effect.getValue();
      }
    }
  }
  if (!readPtr)
    return {};

  Type resultTy = op->getResult(0).getType();
  if (auto tensorTy = dyn_cast<RankedTensorType>(resultTy)) {
    auto freeVarMasks = gpu::toLinearLayout(tensorTy).getFreeVariableMasks();
    auto *ctx = op->getContext();
    if (freeVarMasks.lookup(StringAttr::get(ctx, "warp")) == 0 &&
        freeVarMasks.lookup(StringAttr::get(ctx, "lane")) == 0)
      return {};
    return readPtr;
  }
  // Scalar global loads outside WarpScopeOp execute on every lane/warp.
  return readPtr;
}

// Collect pointer/descriptor operands written in global memory. Returns
// std::nullopt when an operation may write an unknown global address.
std::optional<SmallVector<Value, 2>> getGlobalWritePtrs(Operation *op) {
  if (!op)
    return SmallVector<Value, 2>{};
  if (isOpaqueCall(op))
    return std::nullopt;
  if (isa<PrintOp, AssertOp, GridDependencyLaunchDependentsOp,
          GridDependencyWaitOp, gpu::GlobalScratchAllocOp, AtomicLoadOp,
          AtomicPollOp, nvidia_gpu::TensormapFenceproxyAcquireOp>(op))
    return SmallVector<Value, 2>{};
  if (op->getName().getStringRef() == "amdg.buffer_atomic_load")
    return SmallVector<Value, 2>{};

  auto memEffects = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memEffects)
    return SmallVector<Value, 2>{};

  SmallVector<MemoryEffects::EffectInstance> effects;
  memEffects.getEffects(effects);
  SmallVector<Value, 2> writePtrs;
  for (const auto &effect : effects) {
    if (!isa<GlobalMemory>(effect.getResource()) ||
        !isa<MemoryEffects::Write>(effect.getEffect()))
      continue;
    if (!effect.getValue())
      return std::nullopt;
    writePtrs.push_back(effect.getValue());
  }
  return writePtrs;
}

// Trace SSA provenance to canonical root values (entry kernel pointer
// arguments or global scratch allocations). Returns std::nullopt if any
// contributing root is unknown (may alias anything).
std::optional<SmallPtrSet<Value, 4>>
getPointerRoots(Value ptr, FunctionOpInterface rootFn) {
  SmallPtrSet<Value, 4> roots;
  SmallVector<Value, 8> worklist{ptr};
  SmallPtrSet<Value, 8> visited;

  auto push = [&](Value v) {
    if (v && visited.insert(v).second)
      worklist.push_back(v);
  };

  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    if (auto arg = dyn_cast<BlockArgument>(cur)) {
      Block *block = arg.getOwner();
      Region *region = block->getParent();
      if (block == &region->front()) {
        if (auto func = dyn_cast<FunctionOpInterface>(region->getParentOp())) {
          // Treat entry arguments of the analyzed root function as distinct
          // buffers; callee arguments may alias at call sites.
          if (func != rootFn && !isKernel(func))
            return std::nullopt;
          roots.insert(cur);
          continue;
        }
        if (auto parts = dyn_cast<gpu::WarpSpecializePartitionsOp>(
                region->getParentOp())) {
          unsigned idx = arg.getArgNumber();
          if (idx >= parts.getExplicitCaptures().size())
            return std::nullopt;
          push(parts.getExplicitCaptures()[idx]);
          continue;
        }
        return std::nullopt;
      }
      // Trace CFG block argument through all incoming edges.
      unsigned idx = arg.getArgNumber();
      for (Block *pred : block->getPredecessors()) {
        auto branch = dyn_cast<BranchOpInterface>(pred->getTerminator());
        if (!branch)
          return std::nullopt;
        for (unsigned i = 0; i < branch->getNumSuccessors(); ++i) {
          if (branch->getSuccessor(i) != block)
            continue;
          auto ops = branch.getSuccessorOperands(i);
          if (idx >= ops.size() || ops.isOperandProduced(idx))
            return std::nullopt;
          push(ops[idx]);
        }
      }
      continue;
    }

    Operation *def = cur.getDefiningOp();
    if (!def)
      return std::nullopt;
    if (isa<gpu::GlobalScratchAllocOp>(def)) {
      roots.insert(cur);
      continue;
    }
    if (auto addptr = dyn_cast<AddPtrOp>(def)) {
      push(addptr.getPtr());
    } else if (auto splat = dyn_cast<SplatOp>(def)) {
      push(splat.getSrc());
    } else if (auto bcast = dyn_cast<BroadcastOp>(def)) {
      push(bcast.getSrc());
    } else if (auto expand = dyn_cast<ExpandDimsOp>(def)) {
      push(expand.getSrc());
    } else if (auto reshape = dyn_cast<ReshapeOp>(def)) {
      push(reshape.getSrc());
    } else if (auto trans = dyn_cast<TransOp>(def)) {
      push(trans.getSrc());
    } else if (auto join = dyn_cast<JoinOp>(def)) {
      push(join.getLhs());
      push(join.getRhs());
    } else if (auto split = dyn_cast<SplitOp>(def)) {
      push(split.getSrc());
    } else if (auto bitcast = dyn_cast<BitcastOp>(def)) {
      push(bitcast.getSrc());
    } else if (auto cvt = dyn_cast<gpu::ConvertLayoutOp>(def)) {
      push(cvt.getSrc());
    } else if (auto mtd = dyn_cast<MakeTensorDescOp>(def)) {
      push(mtd.getBase());
    } else if (auto sel = dyn_cast<arith::SelectOp>(def)) {
      push(sel.getTrueValue());
      push(sel.getFalseValue());
    } else if (def->getName().getStringRef() == "amdg.make_buffer_desc" ||
               def->getName().getStringRef() ==
                   "amdg.update_tensor_descriptor") {
      if (def->getNumOperands() == 0)
        return std::nullopt;
      push(def->getOperand(0));
    } else {
      return std::nullopt;
    }
  }
  if (roots.empty())
    return std::nullopt;
  return roots;
}

bool mayAliasGlobalPtrs(
    const std::optional<SmallPtrSet<Value, 4>> &readRoots,
    const std::optional<SmallPtrSet<Value, 4>> &writeRoots) {
  if (!readRoots || !writeRoots)
    return true;
  for (Value root : *readRoots)
    if (writeRoots->contains(root))
      return true;
  return false;
}

} // namespace

SmallVector<Demand>
discoverReplicatedGlobalReadDemands(const MembarCFG<OpModel> &cfg) {
  SmallVector<Demand> demands;
  if (cfg.nodes.empty())
    return demands;

  FunctionOpInterface rootFn =
      cfg.nodes.front().op->getParentOfType<FunctionOpInterface>();
  DenseMap<Value, std::optional<SmallPtrSet<Value, 4>>> rootsCache;
  auto cachedRoots =
      [&](Value ptr) -> const std::optional<SmallPtrSet<Value, 4>> & {
    auto [it, inserted] = rootsCache.try_emplace(ptr);
    if (inserted)
      it->second = getPointerRoots(ptr, rootFn);
    return it->second;
  };

  // Precompute global write descriptors per CFG node.
  SmallVector<std::optional<SmallVector<Value, 2>>> nodeWrites(
      cfg.nodes.size(), SmallVector<Value, 2>{});
  for (auto [id, node] : llvm::enumerate(cfg.nodes))
    nodeWrites[id] = getGlobalWritePtrs(node.op);

  for (unsigned source = 0; source < cfg.nodes.size(); ++source) {
    Value readPtr = getWarpReplicatedGlobalReadPtr(cfg.nodes[source].op);
    if (!readPtr)
      continue;
    const auto &readRoots = cachedRoots(readPtr);
    walkEdges(
        cfg, cfg.nodes[source], 0u,
        [&](unsigned sink, unsigned, bool) -> std::optional<unsigned> {
          const auto &writes = nodeWrites[sink];
          bool aliases = !writes.has_value();
          if (!aliases) {
            for (Value writePtr : *writes) {
              if (mayAliasGlobalPtrs(readRoots, cachedRoots(writePtr))) {
                aliases = true;
                break;
              }
            }
          }
          if (aliases) {
            demands.push_back({source, sink, SyncKind::GlobalReadBarrier});
            return std::nullopt;
          }
          return 0u;
        },
        bit(SyncKind::GlobalReadBarrier));
  }
  coalesceDemands(demands);
  return demands;
}

void coalesceDemands(SmallVectorImpl<Demand> &demands) {
  // Ordered handoffs subsume ordinary demands, which subsume loop-carried ones.
  auto key = [](const Demand &d) {
    return std::tuple(d.source, d.sink, d.first, d.path == Path::LoopCarried,
                      d.path == Path::Any);
  };
  llvm::sort(demands,
             [&](const Demand &a, const Demand &b) { return key(a) < key(b); });
  auto sameTerminals = [](const Demand &a, const Demand &b) {
    return a.source == b.source && a.sink == b.sink && a.first == b.first;
  };
  demands.erase(llvm::unique(demands, sameTerminals), demands.end());
}

} // namespace mlir::triton::membar
