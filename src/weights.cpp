#include "weights.h"

#include "log.h"

#include <cstring>
#include <fcntl.h>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

struct TypeInfo {
    DType t;
    const char *name;
    int64_t block_elems, block_bytes;
    int gguf_id;
    const char *st_name;
};

const TypeInfo kTypes[] = {
    {DType::F32, "F32", 1, 4, 0, "F32"},
    {DType::F16, "F16", 1, 2, 1, "F16"},
    {DType::BF16, "BF16", 1, 2, 30, "BF16"},
    {DType::U32, "U32", 1, 4, -1, "U32"},
    {DType::U8, "U8", 1, 1, -1, "U8"},
    {DType::F8_E4M3, "F8_E4M3", 1, 1, -1, "F8_E4M3"},
    {DType::Q8_0, "Q8_0", 32, 34, 8, nullptr},
    {DType::Q2_K, "Q2_K", 256, 84, 10, nullptr},
    {DType::Q4_K, "Q4_K", 256, 144, 12, nullptr},
    {DType::Q6_K, "Q6_K", 256, 210, 14, nullptr},
    {DType::IQ2_XXS, "IQ2_XXS", 256, 66, 16, nullptr},
    {DType::IQ2_XS, "IQ2_XS", 256, 74, 17, nullptr},
    {DType::IQ2_S, "IQ2_S", 256, 82, 22, nullptr},
    {DType::IQ3_XXS, "IQ3_XXS", 256, 98, 18, nullptr},
    {DType::IQ3_S, "IQ3_S", 256, 110, 21, nullptr},
    {DType::IQ1_M, "IQ1_M", 256, 56, 29, nullptr},
    {DType::IQ4_NL, "IQ4_NL", 32, 18, 20, nullptr},
    {DType::IQ4_XS, "IQ4_XS", 256, 136, 23, nullptr},
};

const TypeInfo &info(DType t) {
    for (const auto &ti : kTypes)
        if (ti.t == t) return ti;
    M5E_FAIL("dtype %d has no type info", (int)t);
}

DType from_gguf(uint32_t id, const std::string &tensor) {
    for (const auto &ti : kTypes)
        if (ti.gguf_id == (int)id) return ti.t;
    M5E_FAIL("tensor %s: unsupported ggml type %u", tensor.c_str(), id);
}

DType from_safetensors(const std::string &s, const std::string &tensor) {
    for (const auto &ti : kTypes)
        if (ti.st_name && s == ti.st_name) return ti.t;
    M5E_FAIL("tensor %s: unsupported safetensors dtype %s", tensor.c_str(), s.c_str());
}

uint64_t expected_bytes(const Tensor &t) {
    const TypeInfo &ti = info(t.dtype);
    int64_t n = 1;
    for (int64_t d : t.shape)
        if (d < 0 || __builtin_mul_overflow(n, d, &n)) M5E_FAIL("tensor %s: bad shape", t.name.c_str());
    int64_t inner = t.shape.empty() ? 1 : t.shape.back();
    if (inner % ti.block_elems != 0)
        M5E_FAIL("tensor %s: inner dim not a multiple of %s block %lld", t.name.c_str(), ti.name,
                 (long long)ti.block_elems);
    return (uint64_t)(n / ti.block_elems * ti.block_bytes);
}

struct Reader {
    const MappedFile &f;
    size_t p = 0;

    void need(uint64_t n) {
        if (n > f.size - p) M5E_FAIL("%s: truncated at offset %zu", f.path.c_str(), p);
    }
    template <typename T> T get() {
        need(sizeof(T));
        T v;
        memcpy(&v, f.base + p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        uint64_t n = get<uint64_t>();
        need(n);
        std::string s((const char *)f.base + p, n);
        p += n;
        return s;
    }
};

GgufValue read_value(Reader &r, uint32_t type) {
    GgufValue v;
    v.type = type;
    switch (type) {
    case 0: v.u = r.get<uint8_t>(); break;
    case 1: v.i = r.get<int8_t>(); break;
    case 2: v.u = r.get<uint16_t>(); break;
    case 3: v.i = r.get<int16_t>(); break;
    case 4: v.u = r.get<uint32_t>(); break;
    case 5: v.i = r.get<int32_t>(); break;
    case 6: v.f = r.get<float>(); break;
    case 7: v.u = r.get<uint8_t>(); break;
    case 8: v.s = r.str(); break;
    case 9: {
        v.arr_type = r.get<uint32_t>();
        if (v.arr_type > 12) M5E_FAIL("%s: unknown gguf array type %u at offset %zu", r.f.path.c_str(), v.arr_type, r.p);
        uint64_t n = r.get<uint64_t>();
        r.need(n);
        v.arr.reserve(n);
        for (uint64_t k = 0; k < n; k++) v.arr.push_back(read_value(r, v.arr_type));
        break;
    }
    case 10: v.u = r.get<uint64_t>(); break;
    case 11: v.i = r.get<int64_t>(); break;
    case 12: v.f = r.get<double>(); break;
    default: M5E_FAIL("%s: unknown gguf value type %u at offset %zu", r.f.path.c_str(), type, r.p);
    }
    return v;
}

void load_gguf(WeightFile &w, const MappedFile &f) {
    Reader r{f};
    if (r.get<uint32_t>() != 0x46554747u) M5E_FAIL("%s: bad gguf magic", f.path.c_str());
    w.gguf_version = r.get<uint32_t>();
    if (w.gguf_version != 3) M5E_FAIL("%s: unsupported gguf version %u", f.path.c_str(), w.gguf_version);
    uint64_t n_tensors = r.get<uint64_t>(), n_kv = r.get<uint64_t>();
    uint64_t alignment = 32;
    for (uint64_t k = 0; k < n_kv; k++) {
        std::string key = r.str();
        GgufValue v = read_value(r, r.get<uint32_t>());
        if (key == "general.alignment") {
            if (v.type != 4 || v.u == 0 || (v.u & (v.u - 1)) != 0)
                M5E_FAIL("%s: general.alignment must be a non-zero power of two u32", f.path.c_str());
            alignment = v.u;
        }
        w.gguf_meta.emplace_back(std::move(key), std::move(v));
    }
    std::vector<uint64_t> offsets;
    for (uint64_t k = 0; k < n_tensors; k++) {
        Tensor t;
        t.name = r.str();
        uint32_t nd = r.get<uint32_t>();
        std::vector<int64_t> ne(nd);
        for (auto &x : ne) x = (int64_t)r.get<uint64_t>();
        t.shape.assign(ne.rbegin(), ne.rend());
        t.dtype = from_gguf(r.get<uint32_t>(), t.name);
        offsets.push_back(r.get<uint64_t>());
        w.tensors.push_back(std::move(t));
    }
    size_t data_start = (r.p + alignment - 1) / alignment * alignment;
    for (size_t k = 0; k < w.tensors.size(); k++) {
        Tensor &t = w.tensors[k];
        t.bytes = expected_bytes(t);
        if (data_start > f.size || offsets[k] > f.size - data_start || t.bytes > f.size - data_start - offsets[k])
            M5E_FAIL("%s: tensor %s exceeds file size", f.path.c_str(), t.name.c_str());
        t.data = f.base + data_start + offsets[k];
    }
}

void load_safetensors(WeightFile &w, const MappedFile &f) {
    Reader r{f};
    uint64_t n = r.get<uint64_t>();
    r.need(n);
    Json h = json_parse(std::string_view((const char *)f.base + 8, n));
    if (h.kind != Json::Object) M5E_FAIL("%s: safetensors header is not an object", f.path.c_str());
    size_t data_start = 8 + n;
    for (const auto &kv : h.obj) {
        if (kv.first == "__metadata__") {
            for (const auto &m : kv.second.obj) {
                const std::string &val = m.second.as_string();
                bool seen = false;
                for (const auto &e : w.st_meta) {
                    if (e.first != m.first) continue;
                    if (e.second != val) M5E_FAIL("%s: __metadata__ %s differs between shards", f.path.c_str(), m.first.c_str());
                    seen = true;
                }
                if (!seen) w.st_meta.emplace_back(m.first, val);
            }
            continue;
        }
        Tensor t;
        t.name = kv.first;
        t.dtype = from_safetensors(kv.second.at("dtype").as_string(), t.name);
        for (const auto &d : kv.second.at("shape").arr) t.shape.push_back(d.as_int());
        const Json &off = kv.second.at("data_offsets");
        if (off.arr.size() != 2) M5E_FAIL("%s: tensor %s data_offsets must have 2 entries", f.path.c_str(), t.name.c_str());
        int64_t ob = off.arr[0].as_int(), oe = off.arr[1].as_int();
        if (ob < 0 || oe < ob) M5E_FAIL("%s: tensor %s has bad data_offsets", f.path.c_str(), t.name.c_str());
        uint64_t b = (uint64_t)ob, e = (uint64_t)oe;
        t.bytes = e - b;
        if (t.bytes != expected_bytes(t))
            M5E_FAIL("%s: tensor %s has %llu bytes, expected %llu", f.path.c_str(), t.name.c_str(),
                     (unsigned long long)t.bytes, (unsigned long long)expected_bytes(t));
        if (e > f.size - data_start) M5E_FAIL("%s: tensor %s exceeds file size", f.path.c_str(), t.name.c_str());
        t.data = f.base + data_start + b;
        w.tensors.push_back(std::move(t));
    }
}

bool ends_with(const std::string &s, const char *suffix) {
    size_t n = strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

}

const char *dtype_name(DType t) { return info(t).name; }

MappedFile::MappedFile(const std::string &p) : path(p) {
    int fd = open(p.c_str(), O_RDONLY);
    if (fd < 0) M5E_FAIL("cannot open %s", p.c_str());
    struct stat st;
    if (fstat(fd, &st) != 0) M5E_FAIL("cannot stat %s", p.c_str());
    size = (size_t)st.st_size;
    void *m = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) M5E_FAIL("cannot mmap %s", p.c_str());
    base = (const uint8_t *)m;
}

MappedFile::~MappedFile() { munmap((void *)base, size); }

WeightFile load_weights(const std::string &path) {
    WeightFile w;
    struct stat st;
    if (stat(path.c_str(), &st) != 0) M5E_FAIL("cannot stat %s", path.c_str());
    if (S_ISDIR(st.st_mode) && stat((path + "/model.m5w").c_str(), &st) == 0) {
        M5E_LOG("mmap %s/model.m5w", path.c_str());
        w.format = "m5w";
        w.files.push_back(std::make_unique<MappedFile>(path + "/model.m5w"));
        load_safetensors(w, *w.files.back());
    } else if (S_ISDIR(st.st_mode)) {
        std::string index = path + "/model.safetensors.index.json";
        Json j = json_parse_file(index);
        std::set<std::string> shards;
        for (const auto &kv : j.at("weight_map").obj) shards.insert(kv.second.as_string());
        w.format = "safetensors";
        for (const auto &s : shards) {
            M5E_LOG("mmap %s/%s", path.c_str(), s.c_str());
            w.files.push_back(std::make_unique<MappedFile>(path + "/" + s));
            load_safetensors(w, *w.files.back());
        }
    } else if (ends_with(path, ".gguf")) {
        M5E_LOG("mmap %s", path.c_str());
        w.format = "gguf";
        w.files.push_back(std::make_unique<MappedFile>(path));
        load_gguf(w, *w.files.back());
    } else if (ends_with(path, ".safetensors")) {
        M5E_LOG("mmap %s", path.c_str());
        w.format = "safetensors";
        w.files.push_back(std::make_unique<MappedFile>(path));
        load_safetensors(w, *w.files.back());
    } else {
        M5E_FAIL("%s: expected a .gguf file, a .safetensors file or a directory with model.safetensors.index.json",
                 path.c_str());
    }
    M5E_LOG("loaded %zu tensors from %zu file(s)", w.tensors.size(), w.files.size());
    return w;
}
