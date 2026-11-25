#include "json.h"

#include "log.h"

#include <cstdlib>
#include <fstream>
#include <sstream>

namespace {

struct Parser {
    std::string_view t;
    size_t p = 0;

    [[noreturn]] void fail(const char *what) const { M5E_FAIL("json: %s at offset %zu", what, p); }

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
    if (!v) M5E_FAIL("json: missing key '%.*s'", (int)key.size(), key.data());
    return *v;
}

int64_t Json::as_int() const {
    if (kind != Number || !is_int) M5E_FAIL("json: value is not an integer");
    return i;
}

double Json::as_double() const {
    if (kind != Number) M5E_FAIL("json: value is not a number");
    return d;
}

const std::string &Json::as_string() const {
    if (kind != String) M5E_FAIL("json: value is not a string");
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
    if (!f) M5E_FAIL("cannot open %s", path.c_str());
    std::stringstream ss;
    ss << f.rdbuf();
    return json_parse(ss.str());
}
