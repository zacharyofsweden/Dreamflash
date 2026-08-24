# Runtime Residency and Routing Fixes Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Preserve device-resident dense tensors, harden expert-cache eviction and ID validation, and make router top-k staging safe for arbitrarily sized GPU tensors.

**Architecture:** Keep host/device ownership decisions at the tensor boundary. Dense conversion and mmap cleanup skip non-host buffers; expert loading rejects invalid IDs before any cache or I/O mutation; cache eviction selects only safe resident entries. Router callbacks copy GPU top-k views into dynamically sized host scratch before stride-aware reads.

**Tech Stack:** C++17/20, ggml backend APIs, Ninja, existing CMake test gates.

---

### Task 1: Protect dense device tensors

**Files:**
- Modify: `core/src/moe/dense_weights.cpp`

**Steps:**

1. Include `ggml-backend.h` and add the host-buffer predicate.
2. Skip non-host tensors before anonymous/pinned allocation and before dropping mmap pages.
3. Run the repository’s C++ formatting/check command if configured.

### Task 2: Harden expert streaming and eviction

**Files:**
- Modify: `core/src/moe/expert_stream_source.h`
- Modify: `core/src/moe/expert_stream_source.cpp`

**Steps:**

1. Count only host dense tensors in automatic cache sizing.
2. Validate every supplied expert ID in both serial and overlap load paths, set `fatal_`, and return false on the first invalid ID.
3. Add generation-aware, in-flight-aware tail eviction and use it from serial/async loads and explicit budget shrinking.
4. Remove temporary `[DEBUG]` printfs from the streamer.

### Task 3: Make router top-k synchronization dynamic

**Files:**
- Modify: `core/src/moe/router_hook.h`
- Modify: `core/src/moe/router_hook.cpp`

**Steps:**

1. Add the dynamic `sync_topk_ptr` scratch helper and use it in eval and routing-ready callbacks.
2. Make route-ahead watchdog ID reads use the synchronized host view.
3. Propagate `load_layer` failure from `on_eval`.
4. Remove temporary `[DEBUG]` printfs from the router.

### Task 4: Verify

**Files:**
- Build artifact: `C:/Users/zacha/BigMoeOnEdge/build-hip`

**Steps:**

1. Inspect the final diff and confirm only requested runtime files plus this plan are changed.
2. Run `ninja -C C:/Users/zacha/BigMoeOnEdge/build-hip bmoe-cli`.
3. Report the command exit status and any remaining validation limitation.
