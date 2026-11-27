#include "json.h"

#include "log.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace {

struct Parser {
    std::string_view t;
    size_t p = 0;

    [[noreturn]] void fail(const char *what) const { METINE_FAIL("json: %s at offset %zu", what, p); }

    void ws() {
        while (p < t.size() && (t[p] == ' ' || t[p] == '\n' || t[p] == '\r' || t[p] == '\t')) p++;
    }

    char peek() {
        ws();
        if (p >= t.size()) fail("unexpected end");
        return t[p];
    }

    void expect(char c) {
        if (peek() != c) fail("unexpected character");
        p++;
    }

    void lit(std::string_view w) {
        if (t.substr(p, w.size()) != w) fail("bad literal");
        p += w.size();
    }

    unsigned hex4() {
        if (p + 4 > t.size()) fail("short \\u escape");
        unsigned v = 0;
        for (int k = 0; k < 4; k++) {
            char c = t[p++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else fail("bad hex digit");
        }
        return v;
    }

    static void utf8(std::string &out, unsigned cp) {
        if (cp < 0x80) out += (char)cp;
        else if (cp < 0x800) {
            out += (char)(0xC0 | (cp >> 6));
            out += (char)(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += (char)(0xE0 | (cp >> 12));
            out += (char)(0x80 | ((cp >> 6) & 0x3F));
            out += (char)(0x80 | (cp & 0x3F));
        } else {
            out += (char)(0xF0 | (cp >> 18));
            out += (char)(0x80 | ((cp >> 12) & 0x3F));
            out += (char)(0x80 | ((cp >> 6) & 0x3F));
            out += (char)(0x80 | (cp & 0x3F));
        }
    }

    std::string str() {
        expect('"');
        std::string out;
        while (true) {
            if (p >= t.size()) fail("unterminated string");
            char c = t[p++];
            if (c == '"') break;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (p >= t.size()) fail("unterminated escape");
            char e = t[p++];
            switch (e) {
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                unsigned cp = hex4();
                if (cp >= 0xD800 && cp < 0xDC00) {
                    if (t.substr(p, 2) != "\\u") fail("lone high surrogate");
                    p += 2;
                    unsigned lo = hex4();
                    if (lo < 0xDC00 || lo >= 0xE000) fail("bad low surrogate");
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                utf8(out, cp);
                break;
            }
            default: fail("bad escape");
            }
        }
        return out;
    }

    Json num() {
        size_t start = p;
        bool is_int = true;
        if (t[p] == '-') p++;
        if (p >= t.size() || t[p] < '0' || t[p] > '9') fail("unexpected character");
        while (p < t.size()) {
            char c = t[p];
            if (c >= '0' && c <= '9') p++;
            else if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
                is_int = false;
                p++;
            } else break;
        }
        std::string tok(t.substr(start, p - start));
        Json j;
        j.kind = Json::Number;
        char *end = nullptr;
        j.d = strtod(tok.c_str(), &end);
        if (end != tok.c_str() + tok.size()) fail("bad number");
        if (is_int) {
            j.is_int = true;
            j.i = strtoll(tok.c_str(), &end, 10);
        }
        return j;
    }

    Json value() {
        char c = peek();
        Json j;
        if (c == '{') {
            p++;
            j.kind = Json::Object;
            if (peek() == '}') {
                p++;
                return j;
            }
            while (true) {
                std::string k = str();
                expect(':');
                j.obj.emplace_back(std::move(k), value());
                char n = peek();
                p++;
                if (n == '}') break;
                if (n != ',') fail("expected , or }");
            }
        } else if (c == '[') {
            p++;
            j.kind = Json::Array;
            if (peek() == ']') {
                p++;
                return j;
            }
            while (true) {
                j.arr.push_back(value());
                char n = peek();
                p++;
                if (n == ']') break;
                if (n != ',') fail("expected , or ]");
            }
        } else if (c == '"') {
            j.kind = Json::String;
            j.s = str();
        } else if (c == 't') {
            lit("true");
            j.kind = Json::Bool;
            j.b = true;
        } else if (c == 'f') {
            lit("false");
            j.kind = Json::Bool;
        } else if (c == 'n') {
            lit("null");
        } else {
            j = num();
        }
        return j;
    }
};

}

const Json *Json::find(std::string_view key) const {
    for (const auto &kv : obj)
        if (kv.first == key) return &kv.second;
    return nullptr;
}

const Json &Json::at(std::string_view key) const {
    const Json *v = find(key);
    if (!v) METINE_FAIL("json: missing key '%.*s'", (int)key.size(), key.data());
    return *v;
}

int64_t Json::as_int() const {
    if (kind != Number || !is_int) METINE_FAIL("json: value is not an integer");
    return i;
}

double Json::as_double() const {
    if (kind != Number) METINE_FAIL("json: value is not a number");
    return d;
}

const std::string &Json::as_string() const {
    if (kind != String) METINE_FAIL("json: value is not a string");
    return s;
}

Json json_parse(std::string_view text) {
    Parser ps{text};
    Json j = ps.value();
    ps.ws();
    if (ps.p != text.size()) ps.fail("trailing data");
    return j;
}

Json json_parse_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) METINE_FAIL("cannot open %s", path.c_str());
    std::stringstream ss;
    ss << f.rdbuf();
    return json_parse(ss.str());
}

std::string json_dump(const Json &j, bool compact, bool sort_keys) {
    const char *item = compact ? "," : ", ", *kv = compact ? ":" : ": ";
    switch (j.kind) {
    case Json::Null: return "null";
    case Json::Bool: return j.b ? "true" : "false";
    case Json::Number: {
        if (j.is_int) return std::to_string(j.i);
        if (j.d != j.d) return "NaN";
        if (j.d == INFINITY || j.d == -INFINITY) return j.d > 0 ? "Infinity" : "-Infinity";
        char buf[64];
        const auto r = std::to_chars(buf, buf + sizeof(buf), j.d, std::chars_format::scientific);
        const std::string sci(buf, r.ptr);
        const size_t epos = sci.find('e');
        const int exp = std::stoi(sci.substr(epos + 1));
        if (exp < -4 || exp >= 16) return sci;
        const bool neg = sci[0] == '-';
        std::string digits;
        for (size_t k = neg; k < epos; k++)
            if (sci[k] != '.') digits += sci[k];
        std::string out;
        if (exp < 0) out = "0." + std::string((size_t)(-exp - 1), '0') + digits;
        else if (digits.size() <= (size_t)exp + 1) out = digits + std::string((size_t)exp + 1 - digits.size(), '0') + ".0";
        else out = digits.substr(0, (size_t)exp + 1) + "." + digits.substr((size_t)exp + 1);
        return (neg ? "-" : "") + out;
    }
    case Json::String: {
        std::string o = "\"";
        for (unsigned char c : j.s) {
            if (c == '"') o += "\\\"";
            else if (c == '\\') o += "\\\\";
            else if (c == '\n') o += "\\n";
            else if (c == '\r') o += "\\r";
            else if (c == '\t') o += "\\t";
            else if (c == '\b') o += "\\b";
            else if (c == '\f') o += "\\f";
            else if (c < 0x20) {
                char b[8];
                snprintf(b, sizeof(b), "\\u%04x", c);
                o += b;
            } else o += (char)c;
        }
        return o + "\"";
    }
    case Json::Array: {
        std::string o = "[";
        for (size_t k = 0; k < j.arr.size(); k++) o += (k ? item : "") + json_dump(j.arr[k], compact, sort_keys);
        return o + "]";
    }
    case Json::Object: {
        std::vector<const std::pair<std::string, Json> *> kvs;
        for (const auto &e : j.obj) kvs.push_back(&e);
        if (sort_keys) std::stable_sort(kvs.begin(), kvs.end(), [](auto a, auto b) { return a->first < b->first; });
        std::string o = "{";
        for (size_t k = 0; k < kvs.size(); k++) {
            Json key;
            key.kind = Json::String;
            key.s = kvs[k]->first;
            o += (k ? item : "") + json_dump(key, compact, sort_keys) + kv + json_dump(kvs[k]->second, compact, sort_keys);
        }
        return o + "}";
    }
    }
    METINE_FAIL("json: bad kind");
}
