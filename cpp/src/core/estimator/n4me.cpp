// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// N4ME v1: portable fitted estimator state.
//
//   "N4ME" | u32 format | u32 writer ABI major, minor, patch
//   u32 len + method_id
//   u32 n_params, each: u32 len + name | u32 type | u64 count | count x (i64|f64)
//   u64 capabilities | u64 n_features_in | u64 n_outputs
//   u32 n_blocks, each: u32 tag | u64 len | bytes
//   u64 FNV-1a-64 of all preceding bytes
//
// All integers little-endian. Parameters are stored resolved (explicit or
// default), so a payload does not depend on the reader's defaults, except
// an optional enum or a parameter declared elided at its default
// (Params::elided), which is omitted. Only such a parameter may be missing at
// import, where it takes that default: a payload written before the method
// declared it imports unchanged and keeps its bytes on re-export. When such a
// default changes, `formerly_zero` keeps the meaning of the omission.

#include <algorithm>
#include <cstring>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include "core/common/context.hpp"
#include "core/estimator/spec.hpp"

namespace n4m::estimator {

namespace {

constexpr unsigned char kMagic[4] = {'N', '4', 'M', 'E'};
constexpr std::uint64_t kMaxName = 256;
constexpr std::uint64_t kMaxBlocks = 64;

std::uint64_t fnv1a64(const unsigned char* data, std::size_t size) noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < size; ++i) {
        h ^= data[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

class Writer {
  public:
    explicit Writer(std::vector<unsigned char>& out) : out_(out) {}
    void u32(std::uint32_t v) { le(v, 4); }
    void u64(std::uint64_t v) { le(v, 8); }
    void f64(double v) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &v, 8);
        le(bits, 8);
    }
    void bytes(const void* p, std::size_t n) {
        const auto* c = static_cast<const unsigned char*>(p);
        out_.insert(out_.end(), c, c + n);
    }
    void str(const char* s) {
        const std::size_t n = std::strlen(s);
        u32(static_cast<std::uint32_t>(n));
        bytes(s, n);
    }

  private:
    void le(std::uint64_t v, int n) {
        for (int i = 0; i < n; ++i) out_.push_back(static_cast<unsigned char>(v >> (8 * i)));
    }
    std::vector<unsigned char>& out_;
};

class Reader {
  public:
    Reader(const unsigned char* p, std::size_t n) : p_(p), n_(n) {}
    bool u32(std::uint32_t& v) {
        std::uint64_t w = 0;
        if (!le(w, 4)) return false;
        v = static_cast<std::uint32_t>(w);
        return true;
    }
    bool u64(std::uint64_t& v) { return le(v, 8); }
    bool f64(double& v) {
        std::uint64_t bits = 0;
        if (!le(bits, 8)) return false;
        std::memcpy(&v, &bits, 8);
        return true;
    }
    bool take(std::size_t n, const unsigned char*& out) {
        if (n > n_ - pos_) return false;
        out = p_ + pos_;
        pos_ += n;
        return true;
    }
    bool str(std::string& s, std::uint64_t max_len) {
        std::uint32_t n = 0;
        const unsigned char* data = nullptr;
        if (!u32(n) || n > max_len || !take(n, data)) return false;
        s.assign(reinterpret_cast<const char*>(data), n);
        return true;
    }
    std::size_t remaining() const noexcept { return n_ - pos_; }

  private:
    bool le(std::uint64_t& v, int n) {
        if (static_cast<std::size_t>(n) > n_ - pos_) return false;
        v = 0;
        for (int i = 0; i < n; ++i) v |= static_cast<std::uint64_t>(p_[pos_ + static_cast<std::size_t>(i)]) << (8 * i);
        pos_ += static_cast<std::size_t>(n);
        return true;
    }
    const unsigned char* p_;
    std::size_t n_;
    std::size_t pos_ = 0;
};

bool is_int_type(std::uint32_t t) noexcept {
    return t == N4M_METHOD_PARAM_INT || t == N4M_METHOD_PARAM_BOOL || t == N4M_METHOD_PARAM_ENUM ||
           t == N4M_METHOD_PARAM_INT_ARRAY;
}

n4m_status_t corrupt(n4m_context_t* ctx, const char* what) {
    set_error(ctx, what);
    return N4M_ERR_CORRUPT_BUFFER;
}


// Parameter names stored in an N4ME payload, read without consuming `r`.
bool payload_param_names(Reader r, std::vector<std::string>& names) {
    std::uint32_t n = 0;
    if (!r.u32(n)) return false;
    for (std::uint32_t k = 0; k < n; ++k) {
        std::string name;
        std::uint32_t type = 0;
        std::uint64_t count = 0;
        const unsigned char* skipped = nullptr;
        if (!r.str(name, kMaxName) || !r.u32(type) || !r.u64(count) ||
            count > r.remaining() / 8 || !r.take(static_cast<std::size_t>(count) * 8, skipped)) {
            return false;
        }
        names.push_back(std::move(name));
    }
    return true;
}

bool declares_all(const MethodSpec& spec, const std::vector<std::string>& names) {
    return std::all_of(names.begin(), names.end(), [&spec](const std::string& name) {
        return param_index(spec, name.c_str()) >= 0;
    });
}

// Centring and scaling options without effect, stored up to release 1.10: read
// and dropped. AOM-PLS keeps its two centring options, which act.
bool retired_param(const std::string& method_id, const std::string& name) {
    const bool scale = name == "scale_x" || name == "scale_y";
    if (method_id == "aom_pop.aom_pls") return scale;
    return (method_id == "aom_pop.pop_pls" || method_id == "aom_pop.operator_pls_stack") &&
           (scale || name == "center_x" || name == "center_y");
}

// Omitted in a state when it is 0, the default up to release 1.10.
bool formerly_zero(const Params& params, std::int32_t i) {
    const std::string method_id = params.spec().method_id, name = params.spec().params[i].name;
    return (method_id == "models.sparse.sparse_pls_da" && name == "classifier") ||
           (method_id == "models.local.lw_pls" && name == "lambda_in_similarity" &&
            params.get_int("mode") == 0);
}

bool omitted(const Params& params, std::int32_t i) {
    const ParamSpec& p = params.spec().params[i];
    if (!formerly_zero(params, i)) return params.elided(i);
    return is_int_type(p.type) ? params.get_int(p.name) == 0 : params.get_double(p.name) == 0.0;
}

std::string resolve_former_id(const Reader& r, const std::string& method_id) {
    const MethodSpec* named = method_at(method_index(method_id.c_str()));
    std::vector<std::string> names;
    if (named == nullptr || !payload_param_names(r, names) || declares_all(*named, names)) {
        return method_id;
    }
    for (std::int32_t i = 0; i < method_count(); ++i) {
        const MethodSpec& spec = *method_at(i);
        if (spec.former_id != nullptr && method_id == spec.former_id && declares_all(spec, names)) {
            return spec.method_id;
        }
    }
    return method_id;
}

// Methods whose calculation was corrected without a change of their state, and
// the first writer ABI minor that has the corrected one. An older state would
// load and give other values than those the model was used with.
struct Correction {
    const char* method_id;
    std::uint32_t minor;
};
constexpr Correction kCorrections[] = {{"preprocessing.alignment.cow_align", 29},
                                       {"preprocessing.alignment.icoshift_align", 29},
                                       {"preprocessing.orthogonalization.epo", 29},
                                       {"preprocessing.scatter.emsc", 29}};

bool corrected_since(const Params& params, std::uint32_t writer_minor) {
    const std::string method_id = params.spec().method_id;
    // Without a shift, icoshift returned the spectra unchanged and still does.
    if (method_id == "preprocessing.alignment.icoshift_align" && params.get_int("max_shift") == 0) {
        return false;
    }
    return std::any_of(std::begin(kCorrections), std::end(kCorrections), [&](const Correction& c) {
        return method_id == c.method_id && writer_minor < c.minor;
    });
}
}  // namespace

n4m_status_t encode_state(n4m_context_t* ctx, const n4m_estimator_s& est,
                          std::vector<unsigned char>& out) {
    std::vector<StateBlock> blocks;
    n4m_status_t st = est.adapter->save_state(ctx, blocks);
    if (st != N4M_OK) return st;
    const MethodSpec& spec = est.params.spec();
    out.clear();
    Writer w(out);
    w.bytes(kMagic, 4);
    w.u32(N4M_ESTIMATOR_SERIALIZATION_FORMAT_VERSION);
    w.u32(N4M_ABI_VERSION_MAJOR);
    w.u32(N4M_ABI_VERSION_MINOR);
    w.u32(N4M_ABI_VERSION_PATCH);
    w.str(spec.method_id);
    std::uint32_t n_written = 0;
    for (std::int32_t i = 0; i < spec.n_params; ++i) n_written += omitted(est.params, i) ? 0u : 1u;
    w.u32(n_written);
    std::vector<std::int64_t> ints;
    std::vector<double> doubles;
    for (std::int32_t i = 0; i < spec.n_params; ++i) {
        const ParamSpec& p = spec.params[i];
        if (omitted(est.params, i)) continue;
        if (!est.params.resolved(i, &ints, &doubles)) {
            set_error_named(ctx, "estimator has no value for required parameter", p.name);
            return N4M_ERR_INVALID_ARGUMENT;
        }
        w.str(p.name);
        w.u32(static_cast<std::uint32_t>(p.type));
        if (is_int_type(p.type)) {
            w.u64(ints.size());
            for (std::int64_t v : ints) w.u64(static_cast<std::uint64_t>(v));
        } else {
            w.u64(doubles.size());
            for (double v : doubles) w.f64(v);
        }
    }
    w.u64(est.adapter->capabilities());
    w.u64(static_cast<std::uint64_t>(est.adapter->n_features_in()));
    w.u64(static_cast<std::uint64_t>(est.adapter->n_outputs()));
    w.u32(static_cast<std::uint32_t>(blocks.size()));
    for (const StateBlock& b : blocks) {
        w.u32(b.tag);
        w.u64(b.bytes.size());
        w.bytes(b.bytes.data(), b.bytes.size());
    }
    w.u64(fnv1a64(out.data(), out.size()));
    return N4M_OK;
}

// Everything after the header, written under the ABI minor `writer_minor`.
static n4m_status_t decode_body(n4m_context_t* ctx, Reader& r, std::uint32_t writer_minor,
                                std::unique_ptr<n4m_estimator_s>& out);

n4m_status_t decode_state(n4m_context_t* ctx, const unsigned char* bytes, std::size_t size,
                          std::uint64_t max_bytes, std::unique_ptr<n4m_estimator_s>& out) {
    if (size > max_bytes) {
        set_error(ctx, "N4ME payload exceeds the context state-size limit");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (size < 4 + 16 + 8 || std::memcmp(bytes, kMagic, 4) != 0) {
        return corrupt(ctx, "not an N4ME payload");
    }
    Reader checksum(bytes + size - 8, 8);
    std::uint64_t stored = 0;
    if (!checksum.u64(stored) || stored != fnv1a64(bytes, size - 8)) {
        return corrupt(ctx, "N4ME checksum mismatch");
    }
    Reader r(bytes + 4, size - 12);
    std::uint32_t format = 0, major = 0, minor = 0, patch = 0;
    if (!r.u32(format) || !r.u32(major) || !r.u32(minor) || !r.u32(patch)) {
        return corrupt(ctx, "truncated N4ME header");
    }
    if (format != N4M_ESTIMATOR_SERIALIZATION_FORMAT_VERSION || major != N4M_ABI_VERSION_MAJOR) {
        set_error(ctx, "unsupported N4ME format or writer ABI major version");
        return N4M_ERR_VERSION_INCOMPATIBLE;
    }
    const n4m_status_t st = decode_body(ctx, r, minor, out);
    if (st != N4M_OK && minor < N4M_ABI_VERSION_MINOR) {
        const std::string reason = ctx->last_error();
        ctx->set_errorf("%s. The model was saved by an earlier release of Methods: fit it again",
                        reason.c_str());
    }
    return st;
}

static n4m_status_t decode_body(n4m_context_t* ctx, Reader& r, std::uint32_t writer_minor,
                                std::unique_ptr<n4m_estimator_s>& out) {
    std::string method_id;
    if (!r.str(method_id, kMaxName)) return corrupt(ctx, "truncated N4ME method id");
    // A released method id later reused by a different method: states whose
    // parameter names the current method does not declare belong to the
    // estimator that lists the id in its catalog legacy_ids (MethodSpec::former_id).
    method_id = resolve_former_id(r, method_id);
    const std::int32_t index = method_index(method_id.c_str());
    if (index < 0 || method_at(index)->kind != N4M_METHOD_ESTIMATOR) {
        set_error_named(ctx, "N4ME payload names no estimator", method_id.c_str());
        return N4M_ERR_UNSUPPORTED;
    }
    const MethodSpec& spec = *method_at(index);
    Params params(spec);
    std::uint32_t n_params = 0;
    if (!r.u32(n_params)) return corrupt(ctx, "truncated N4ME parameter count");
    // A stored package convention is evidence of the selected preset, never
    // an override. Check after reading the selector, independent of wire order.
    std::vector<std::int64_t> internal(static_cast<std::size_t>(spec.n_params - spec.public_count()), -1);
    for (std::uint32_t k = 0; k < n_params; ++k) {
        std::string name;
        std::uint32_t type = 0;
        std::uint64_t count = 0;
        if (!r.str(name, kMaxName) || !r.u32(type) || !r.u64(count) ||
            count > r.remaining() / 8) {
            return corrupt(ctx, "truncated N4ME parameter");
        }
        const unsigned char* skipped = nullptr;
        if (retired_param(method_id, name) && r.take(static_cast<std::size_t>(count) * 8, skipped)) {
            continue;
        }
        const std::int32_t pi = param_index(spec, name.c_str());
        if (pi < 0 || static_cast<std::uint32_t>(spec.params[pi].type) != type ||
            params.raw(pi).set) {
            set_error_named(ctx, "N4ME parameter does not match the method", name.c_str());
            return N4M_ERR_CORRUPT_BUFFER;
        }
        n4m_status_t st = N4M_OK;
        if (is_int_type(type)) {
            std::vector<std::int64_t> v(static_cast<std::size_t>(count));
            for (auto& x : v) {
                std::uint64_t u = 0;
                r.u64(u);
                x = static_cast<std::int64_t>(u);
            }
            if (pi >= spec.public_count()) {
                auto& slot = internal[static_cast<std::size_t>(pi - spec.public_count())];
                if (count != 1 || v[0] <= 0 || slot != -1)
                    return corrupt(ctx, "invalid N4ME preset option");
                slot = v[0];
                continue;
            }
            st = params.set_ints(name.c_str(), static_cast<n4m_method_param_type_t>(type), v.data(),
                                 static_cast<std::int64_t>(count));
        } else {
            std::vector<double> v(static_cast<std::size_t>(count));
            for (auto& x : v) r.f64(x);
            st = params.set_doubles(name.c_str(), static_cast<n4m_method_param_type_t>(type), v.data(),
                                    static_cast<std::int64_t>(count));
        }
        if (st != N4M_OK) {
            set_error_named(ctx, "N4ME parameter value is invalid", name.c_str());
            return N4M_ERR_CORRUPT_BUFFER;
        }
    }
    // Only an elided parameter may be missing (it then takes its default);
    // every other parameter must be stored resolved.
    for (std::int32_t i = 0; i < spec.n_params; ++i) {
        if (!params.raw(i).set && formerly_zero(params, i)) {
            const ParamSpec& p = spec.params[i];
            const std::int64_t none = 0;
            const double zero = 0.0;
            const auto st = is_int_type(p.type) ? params.set_ints(p.name, p.type, &none, 1)
                                                : params.set_doubles(p.name, p.type, &zero, 1);
            if (st != N4M_OK) return st;
        }
        if (i >= spec.public_count()) {
            const auto expected = params.elided(i) ? -1 : params.get_int(spec.params[i].name);
            if (internal[static_cast<std::size_t>(i - spec.public_count())] != expected)
                return corrupt(ctx, "N4ME option contradicts preset");
        } else if (!params.raw(i).set && !params.elided(i)) {
            set_error_named(ctx, "N4ME payload omits parameter", spec.params[i].name);
            return N4M_ERR_CORRUPT_BUFFER;
        }
    }
    // Up to release 1.10 robust PLS centred as this preset does, and its states do not say it.
    if (writer_minor < 32 && method_id == "models.regularized.robust_pls" &&
        params.get_int("weighting") == 0) {
        const n4m_status_t st = params.set_enum("preset", "chemometrics_1_4_4");
        if (st != N4M_OK) return st;
    }
    if (corrected_since(params, writer_minor)) {
        set_error_named(ctx, "release 1.10 corrected the calculation of", spec.method_id);
        return N4M_ERR_VERSION_INCOMPATIBLE;
    }
    std::uint64_t caps = 0, n_features = 0, n_outputs = 0;
    std::uint32_t n_blocks = 0;
    if (!r.u64(caps) || !r.u64(n_features) || !r.u64(n_outputs) || !r.u32(n_blocks) ||
        n_blocks > kMaxBlocks) {
        return corrupt(ctx, "truncated N4ME state header");
    }
    std::vector<StateBlock> blocks(n_blocks);
    for (StateBlock& b : blocks) {
        std::uint64_t len = 0;
        const unsigned char* data = nullptr;
        if (!r.u32(b.tag) || !r.u64(len) || len > r.remaining() ||
            !r.take(static_cast<std::size_t>(len), data)) {
            return corrupt(ctx, "truncated N4ME state block");
        }
        b.bytes.assign(data, data + len);
    }
    if (r.remaining() != 0) return corrupt(ctx, "trailing bytes in N4ME payload");

    auto est = std::make_unique<n4m_estimator_s>(index, params, spec.factory(spec));
    n4m_status_t st = est->adapter->load_state(ctx, est->params, blocks);
    if (st == N4M_OK) st = est->adapter->check_params(ctx, est->params);
    if (st != N4M_OK) return st;
    if (est->adapter->capabilities() != caps ||
        static_cast<std::uint64_t>(est->adapter->n_features_in()) != n_features ||
        static_cast<std::uint64_t>(est->adapter->n_outputs()) != n_outputs) {
        return corrupt(ctx, "N4ME header does not match the decoded state");
    }
    est->fitted = true;
    out = std::move(est);
    return N4M_OK;
}

}  // namespace n4m::estimator
