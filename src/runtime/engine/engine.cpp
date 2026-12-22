#include "ninfer/engine.h"

#include "core/device.h"
#include "core/nvtx.h"
#include "core/startup.h"
#include "runtime/contract/sampling.h"
#include "runtime/contract/request.h"
#include "runtime/engine/snapshot_checksum.h"
#include "runtime/engine/causal_score_core.h"
#include "runtime/engine/engine_core.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/saved_prefix_store.h"
#include "runtime/engine/slot_spill_guard.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <timeapi.h>
#endif

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer {
namespace {

DeviceContext initialize_device(const EngineOptions& options) {
    StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaInitialize);
    DeviceContext device(options.device);
    phase.complete();
    return device;
}

runtime::ResolvedRequestOptions resolve_request_options(const ModelSamplingDefaults& defaults,
                                                        SamplingMode mode, RequestOptions options) {
    if (options.execution.thinking.budget && *options.execution.thinking.budget == 0) {
        throw std::invalid_argument("thinking budget must be positive");
    }
    runtime::ResolvedRequestOptions resolved;
    resolved.execution.sampling =
        runtime::resolve_sampling(defaults, mode, options.execution.sampling);
    resolved.execution.requested_output_tokens = options.execution.requested_output_tokens;
    resolved.execution.allow_prefix_reuse      = options.execution.allow_prefix_reuse;
    resolved.execution.thinking                = options.execution.thinking;
    resolved.stop                              = std::move(options.stop);
    resolved.output                            = options.output;
    return resolved;
}

std::string context_capacity_error(std::size_t prompt_tokens, std::uint32_t max_context) {
    return "prepared prompt has " + std::to_string(prompt_tokens) +
           " tokens, exceeding Engine max_context " + std::to_string(max_context);
}

} // namespace

class PreparedPrompt::Impl {
public:
    Impl(PromptSummary prompt_summary, PromptPreparationStats preparation, SamplingMode mode,
         models::qwen3_5::PreparedPrompt prepared)
        : summary(std::move(prompt_summary)), prepare(std::move(preparation)), sampling_mode(mode),
          value(std::move(prepared)) {}

    PromptSummary summary;
    PromptPreparationStats prepare;
    SamplingMode sampling_mode = SamplingMode::Thinking;
    models::qwen3_5::PreparedPrompt value;
};

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty;
    return impl_ != nullptr ? impl_->prepare : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

class GenerationHandle::Impl {
public:
    class Concept {
    public:
        virtual ~Concept() = default;
        virtual GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) = 0;
    };

    template <class Submission>
    class Model final : public Concept {
    public:
        Model(std::shared_ptr<void> keep_alive, Submission submission)
            : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)) {}

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
            return submission_.wait(sink, cancellation);
        }

    private:
        std::shared_ptr<void> keep_alive_;
        Submission submission_;
    };

    template <class Submission>
    Impl(std::shared_ptr<void> keep_alive, Submission submission,
         ResolvedSamplingParameters sampling)
        : state_(std::make_unique<Model<Submission>>(std::move(keep_alive), std::move(submission))),
          sampling_(sampling) {}

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        return state_->wait(sink, cancellation);
    }

    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept {
        return sampling_;
    }

private:
    std::unique_ptr<Concept> state_;
    ResolvedSamplingParameters sampling_;
};

GenerationHandle::GenerationHandle() noexcept                              = default;
GenerationHandle::~GenerationHandle()                                      = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty;
    return impl_ != nullptr ? impl_->resolved_sampling() : empty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(sink, cancellation);
}

namespace {

// Identifies, for slot files, what the stored K/V and states depend on outside the snapshot's own
// configuration block (KV dtype and geometry, draft backend, StateImage layout): the exact
// artifact, the bound weight formats and the global-attention approximation.
std::string slot_model_binding(const LoadSummary& load, const std::string& artifact_identity,
                               const GlobalAttentionOptions& attention) {
    std::ostringstream binding;
    binding << load.architecture << '\n' << load.model_name << '\n';
    for (const auto& format : load.weight_formats) { binding << format << ','; }
    binding << "\nartifact=" << artifact_identity << "\nglobal_attention=";
    if (attention.sparse()) {
        binding << "sparse,top=" << attention.top_blocks << ",sink=" << attention.sink_blocks
                << ",local=" << attention.local_blocks << ",tile=" << attention.tile_columns
                << ",summary=" << attention.summary_tokens
                << ",shortlist=" << attention.shortlist_blocks;
    } else {
        binding << "exact";
    }
    return binding.str();
}

} // namespace

class Engine::Impl {
public:
    using GenerationCore = runtime::EngineCore<runtime::ModelInstance>;
    using ScoringCore    = runtime::CausalScoreCore<runtime::ModelInstance>;
    using Core =
        std::variant<std::monostate, std::unique_ptr<GenerationCore>, std::unique_ptr<ScoringCore>>;

    explicit Impl(EngineOptions engine_options)
        : options(runtime::normalize_engine_options(std::move(engine_options))),
          device(initialize_device(options)) {
        nvtx::ScopedRange load_range(nvtx::Name::EngineLoad, nvtx::Category::Runtime);
        auto constructed  = runtime::construct_model(options, device);
        active            = std::move(constructed.instance);
        load              = std::move(constructed.load);
        sampling_defaults = active->frontend.sampling_defaults();
        StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
        slot_binding = slot_model_binding(load, constructed.artifact_identity,
                                          options.global_attention);
        if (options.purpose == EnginePurpose::CausalScoring) {
            core = std::make_unique<ScoringCore>(*active, device);
        } else {
            if (!options.prefix_save_path.empty()) {
                saved_prefixes = std::make_unique<runtime::SavedPrefixStore>(
                    options.prefix_save_path,
                    // Saved prefixes are reused without anyone asking for it, so they are also
                    // bound to the chunking that produced them.
                    slot_binding + "\nprefill_chunk=" + std::to_string(active->prefill_chunk),
                    options.prefix_save_bytes, options.prefix_save_listener);
            }
            core = std::make_unique<GenerationCore>(*active, device, options,
                                                    std::move(constructed.context_cost),
                                                    saved_prefixes.get());
        }
        if (options.auto_save_evicted) {
            std::visit(
                [&](auto& constructed_core) {
                    if constexpr (requires {
                                      constructed_core->set_eviction_sink(
                                          std::string(),
                                          std::function<void(
                                              std::string,
                                              models::qwen3_5::RetainedSessionSnapshot&&)>());
                                  }) {
                        constructed_core->set_eviction_sink(
                            slot_binding,
                            [this](std::string path,
                                   models::qwen3_5::RetainedSessionSnapshot&& snapshot) {
                                enqueue_write(std::move(path), std::move(snapshot));
                            });
                    }
                },
                core);
        }
        finalize_phase.complete();
    }

    ~Impl() noexcept {
        device.bind_to_current_thread_noexcept();
        core.emplace<std::monostate>();
        stop_writer();
        try {
            device.synchronize();
        } catch (...) {}
    }

    // Auto-save writer: eviction spills enqueue (path, snapshot) here; one background thread
    // publishes each file with the same write-then-rename discipline as an explicit save.
    struct PendingWrite {
        std::string path;
        models::qwen3_5::RetainedSessionSnapshot snapshot;
    };

    void enqueue_write(std::string path, models::qwen3_5::RetainedSessionSnapshot&& snapshot) {
        std::unique_lock lock(writer_mutex);
        if (!writer.joinable()) { writer = std::thread([this] { writer_loop(); }); }
        pending_writes.push_back(PendingWrite{std::move(path), std::move(snapshot)});
        lock.unlock();
        writer_cv.notify_one();
    }

    // Blocks until every enqueued auto-save has been published. Explicit slot operations call
    // this before touching files so a pending write can never be read stale or interleave with
    // a client save of the same path.
    void drain_writes() {
        std::unique_lock lock(writer_mutex);
        writer_cv.wait(lock, [this] { return pending_writes.empty() && !write_in_flight; });
    }

#ifdef _WIN32
    // The scheduling loop polls with a 1 ms condition-variable timeout; the default 15.6 ms
    // Windows timer stretches each poll to a full tick. Declared first so it covers startup
    // and is released only after the core and device are gone.
    struct WindowsTimerResolution {
        WindowsTimerResolution() noexcept { ::timeBeginPeriod(1); }
        ~WindowsTimerResolution() noexcept { ::timeEndPeriod(1); }
        WindowsTimerResolution(const WindowsTimerResolution&)            = delete;
        WindowsTimerResolution& operator=(const WindowsTimerResolution&) = delete;
    };
    WindowsTimerResolution timer_resolution;
#endif

    EngineOptions options;
    DeviceContext device;
    std::unique_ptr<runtime::ModelInstance> active;
    LoadSummary load;
    std::string slot_binding;
    ModelSamplingDefaults sampling_defaults;
    // Outlives the core, whose worker uses it; its destructor finishes the queued writes.
    std::unique_ptr<runtime::SavedPrefixStore> saved_prefixes;
    Core core;

    std::mutex writer_mutex;
    std::condition_variable writer_cv;
    std::deque<PendingWrite> pending_writes;
    bool write_in_flight = false;
    bool writer_stop     = false;
    std::thread writer;
    SlotSpillGuard spill_guard;

private:
    void writer_loop() {
        std::unique_lock lock(writer_mutex);
        while (true) {
            writer_cv.wait(lock, [this] { return writer_stop || !pending_writes.empty(); });
            if (pending_writes.empty()) { break; }
            PendingWrite item = std::move(pending_writes.front());
            pending_writes.pop_front();
            write_in_flight = true;
            lock.unlock();

            SlotAutoSaveEvent event;
            event.path         = item.path;
            event.tokens       = item.snapshot.tokens;
            event.bytes        = item.snapshot.bytes.size();
            const auto started = std::chrono::steady_clock::now();
            try {
                if (const std::optional<std::uint32_t> deeper =
                        spill_guard.blocks(item.path, item.snapshot.tokens)) {
                    // A stale copy of the session must not roll the file back (D3).
                    event.skipped_behind_tokens = deeper;
                } else {
                    write_snapshot_file(item.path, item.snapshot.bytes);
                    spill_guard.note_spilled(item.path, item.snapshot.tokens);
                }
            } catch (const std::exception& error) {
                event.error = error.what();
            } catch (...) {
                event.error = "unknown auto-save failure";
            }
            event.seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            if (options.auto_save_listener) {
                try {
                    options.auto_save_listener(event);
                } catch (...) {}
            }

            lock.lock();
            write_in_flight = false;
            writer_cv.notify_all();
        }
    }

    void stop_writer() noexcept {
        {
            std::scoped_lock lock(writer_mutex);
            writer_stop = true;
        }
        writer_cv.notify_all();
        if (writer.joinable()) {
            try {
                writer.join();
            } catch (...) {}
        }
    }

public:
    static void write_snapshot_file(const std::string& path,
                                    const std::vector<std::uint8_t>& bytes);
};

Engine::Engine(EngineOptions options) {
    StartupObserver startup_observer = options.startup_observer;
    StartupPhaseScope startup_phase(startup_observer, StartupPhase::EngineStartup);
    impl_ = std::make_shared<Impl>(std::move(options));
    startup_phase.complete();
}

Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime);
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    auto prepared      = impl_->active->frontend.prepare(std::move(input), control);
    PromptSummary info = prepared.summary();
    const SamplingMode sampling_mode =
        info.starts_in_reasoning ? SamplingMode::Thinking : SamplingMode::NonThinking;
    if (info.prompt_tokens > impl_->active->capacity) {
        throw std::logic_error("target Frontend admitted a prompt beyond Engine capacity");
    }
    const PromptPreparationStats preparation = prepared.preparation_stats();
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(info, preparation, sampling_mode,
                                                                 std::move(prepared)));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_identity) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime,
                                    static_cast<std::uint64_t>(token_ids.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (token_ids.size() > impl_->active->capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           context_capacity_error(token_ids.size(), impl_->active->capacity));
    }
    auto prepared =
        impl_->active->frontend.prepare_tokens(std::move(token_ids), allow_prefix_identity);
    PromptSummary info = prepared.summary();
    if (info.prompt_tokens > impl_->active->capacity) {
        throw std::logic_error("target Frontend admitted prompt tokens beyond capacity");
    }
    const PromptPreparationStats preparation = prepared.preparation_stats();
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
        info, preparation, SamplingMode::Thinking, std::move(prepared)));
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->active->frontend.tokenize_text(text);
}

CausalScore Engine::score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target,
                                 CausalScoreCapture capture) {
    nvtx::ScopedRange score_range(nvtx::Name::Score, nvtx::Category::Scoring,
                                  static_cast<std::uint64_t>(tokens.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::CausalScoring) {
        throw std::logic_error("score_tokens requires a CausalScoring Engine");
    }
    if (tokens.size() < 2 || tokens.size() > impl_->options.max_context) {
        throw std::invalid_argument("score_tokens token count must be in [2,max_context]");
    }
    if (first_target == 0 || first_target >= tokens.size()) {
        throw std::invalid_argument("score_tokens first_target must be in [1,token_count-1]");
    }
    PreparedPrompt prompt      = prepare_tokens(std::move(tokens), false);
    const std::size_t expected = prompt.summary().prompt_tokens - first_target;
    CausalScore result         = std::visit(
        [&](auto& core) -> CausalScore {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::ScoringCore>>) {
                return core->score(std::move(prompt.impl_->value), first_target, capture);
            } else {
                throw std::logic_error("Engine scoring core is unavailable");
            }
        },
        impl_->core);
    if (result.logprobs.size() != expected ||
        (capture.argmax ? result.argmax.size() != expected : !result.argmax.empty()) ||
        (capture.hidden
             ? result.hidden_size == 0 || result.hidden.size() != expected * result.hidden_size
             : !result.hidden.empty())) {
        throw std::logic_error("target Program returned an invalid causal score shape");
    }
    return result;
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->active->frontend.count_tokens(std::move(input), control);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->sampling_defaults;
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::Generation) {
        throw std::logic_error("submit requires a Generation Engine");
    }
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("PreparedPrompt is empty"); }
    if (observation.live_timings) { observation.phase_timings = true; }
    if (consumer_mode != OutputConsumerMode::Streaming &&
        (observation.live_timings || observation.prompt_progress)) {
        throw std::invalid_argument("live generation observations require a Streaming consumer");
    }

    runtime::ResolvedRequestOptions resolved_options = resolve_request_options(
        impl_->sampling_defaults, prompt.impl_->sampling_mode, std::move(options));
    const ResolvedSamplingParameters resolved_sampling = resolved_options.execution.sampling;

    const PromptSummary prompt_summary = prompt.impl_->summary;
    if (prompt_summary.prompt_tokens > impl_->options.max_context) {
        throw RequestError(
            RequestErrorKind::ContextLengthExceeded,
            context_capacity_error(prompt_summary.prompt_tokens, impl_->options.max_context));
    }
    const double prepare_seconds = prompt.impl_->prepare.seconds;
    if (resolved_options.execution.requested_output_tokens == 0) {
        struct ImmediateSubmission {
            GenerationResult result;
            OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;

            GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
                const bool streaming = consumer_mode == OutputConsumerMode::Streaming;
                if (streaming != (sink != nullptr)) {
                    throw std::invalid_argument(
                        "GenerationHandle wait sink does not match its submitted consumer mode");
                }
                if (cancellation.requested()) { result.finish_reason = FinishReason::Cancelled; }
                return std::move(result);
            }
        } immediate{.consumer_mode = consumer_mode};

        immediate.result.prompt                     = prompt_summary;
        immediate.result.finish_reason              = FinishReason::OutputLimit;
        immediate.result.thinking.configured_budget = resolved_options.execution.thinking.budget;
        immediate.result.timings.prepare_seconds    = prepare_seconds;
        immediate.result.timings.total_seconds      = prepare_seconds;
        prompt.impl_.reset();
        return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
            impl_, std::move(immediate), resolved_sampling));
    }

    return std::visit(
        [&](auto& core) -> GenerationHandle {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::ScoringCore>>) {
                throw std::logic_error("Engine generation core is unavailable");
            } else {
                auto submission = core->submit(std::move(prompt.impl_->value), prompt_summary,
                                               prepare_seconds, std::move(resolved_options),
                                               consumer_mode, observation, pending_deadline);
                return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
                    impl_, std::move(submission), resolved_sampling));
            }
        },
        impl_->core);
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    const OutputConsumerMode consumer_mode =
        sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate;
    return submit(std::move(prompt), std::move(options), consumer_mode, {})
        .wait(sink, cancellation);
}

const EngineOptions& Engine::options() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options;
}

LoadSummary Engine::load_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->load;
}

MemorySummary Engine::memory_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> MemorySummary {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->memory_summary();
            }
        },
        impl_->core);
}

MediaCacheSummary Engine::media_cache_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->active->frontend.media_cache_summary();
}

bool Engine::healthy() const {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& core) -> bool {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return false;
            } else {
                return core->healthy();
            }
        },
        impl_->core);
}

RuntimeStats Engine::runtime_stats() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> RuntimeStats {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->runtime_stats();
            }
        },
        impl_->core);
}

// Write-then-rename keeps a torn write from ever shadowing a good snapshot at `path`. The
// staging name embeds the thread id so a concurrent auto-save of the same path never shares a
// temporary file.
void Engine::Impl::write_snapshot_file(const std::string& path,
                                       const std::vector<std::uint8_t>& bytes) {
    std::ostringstream staging_name;
    staging_name << path << ".tmp." << std::this_thread::get_id();
    const std::string staging = staging_name.str();
    {
        const runtime::SlotFileFooter footer{.checksum = runtime::checksum_of(bytes)};
        std::ofstream file(staging, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
        file.write(reinterpret_cast<const char*>(&footer), sizeof(footer));
        file.close();
        if (!file.good()) {
            file.close();
            (void)std::remove(staging.c_str());
            throw std::invalid_argument("failed to write session snapshot file");
        }
    }
    std::error_code rename_error;
    std::filesystem::rename(staging, path, rename_error);
    if (rename_error) {
        (void)std::remove(staging.c_str());
        throw std::invalid_argument("failed to publish session snapshot file: " +
                                    rename_error.message());
    }
}

SlotSaveResult Engine::save_slot(std::uint32_t lane, const std::string& path,
                                 const std::string& expected_digest) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    const auto started = std::chrono::steady_clock::now();
    // A pending auto-save of the same path must not land after this explicit save.
    impl_->drain_writes();
    const std::string& binding = impl_->slot_binding;
    models::qwen3_5::RetainedSessionSnapshot snapshot = std::visit(
        [&](auto& core) -> models::qwen3_5::RetainedSessionSnapshot {
            if constexpr (requires { core->save_retained_lane(lane, binding, expected_digest,
                                                              path); }) {
                return core->save_retained_lane(lane, binding, expected_digest, path);
            } else {
                throw std::logic_error("session persistence requires a generation Engine");
            }
        },
        impl_->core);

    Impl::write_snapshot_file(path, snapshot.bytes);
    impl_->spill_guard.note_authoritative(path, snapshot.tokens);

    SlotSaveResult result;
    result.tokens         = snapshot.tokens;
    result.bytes          = snapshot.bytes.size();
    result.session_digest = std::move(snapshot.session_digest);
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return result;
}

SlotRestoreResult Engine::restore_slot(std::uint32_t lane, const std::string& path) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    const auto started = std::chrono::steady_clock::now();
    // A restore must read the newest state, including a spill still in the writer queue.
    impl_->drain_writes();

    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::invalid_argument("session snapshot file is unavailable");
    }
    const std::streamsize size = file.tellg();
    if (size <= 0) { throw std::invalid_argument("session snapshot file is empty"); }
    std::vector<std::uint8_t> snapshot(static_cast<std::size_t>(size));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(snapshot.data()), size);
    if (!file.good()) { throw std::invalid_argument("failed to read session snapshot file"); }
    file.close();

    if (!runtime::strip_slot_file_footer(snapshot)) {
        throw std::invalid_argument(
            "session snapshot file is damaged or was written by an older build");
    }
    const std::string& binding = impl_->slot_binding;
    auto restored = std::visit(
        [&](auto& core) -> std::pair<std::uint32_t, std::string> {
            const std::span<const std::uint8_t> bytes(snapshot.data(), snapshot.size());
            if constexpr (requires { core->restore_retained_lane(lane, bytes, binding, path); }) {
                return core->restore_retained_lane(lane, bytes, binding, path);
            } else {
                throw std::logic_error("session persistence requires a generation Engine");
            }
        },
        impl_->core);

    impl_->spill_guard.note_authoritative(path, restored.first);

    SlotRestoreResult result;
    result.tokens         = restored.first;
    result.bytes          = static_cast<std::uint64_t>(size);
    result.session_digest = std::move(restored.second);
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return result;
}

std::uint32_t Engine::erase_slot(std::uint32_t lane, const std::string& expected_digest) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](auto& core) -> std::uint32_t {
            if constexpr (requires { core->erase_retained_lane(lane, expected_digest); }) {
                return core->erase_retained_lane(lane, expected_digest);
            } else {
                throw std::logic_error("session persistence requires a generation Engine");
            }
        },
        impl_->core);
}

std::vector<SlotState> Engine::slot_states() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> std::vector<SlotState> {
            if constexpr (requires { core->slot_states(); }) {
                return core->slot_states();
            } else {
                throw std::logic_error("session persistence requires a generation Engine");
            }
        },
        impl_->core);
}

bool Engine::is_available() const {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return false;
            } else {
                return core != nullptr && core->is_available();
            }
        },
        impl_->core);
}

void Engine::reset_memory_peaks() noexcept {
    if (impl_ == nullptr) { return; }
    std::visit(
        [](auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (!std::is_same_v<CoreState, std::monostate>) {
                core->reset_memory_peaks();
            }
        },
        impl_->core);
}

} // namespace ninfer
