#include "server.h"

#include "chat.h"
#include "inkling_gpu.h"
#include "json.h"
#include "log.h"
#include "qwen_gpu.h"
#include "sampler.h"
#include "tokenizer.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <memory>
#include <netinet/in.h>
#include <set>
#include <sys/socket.h>
#include <unistd.h>

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::string jstr(const std::string &s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c < 0x20) {
            char b[8];
            snprintf(b, sizeof(b), "\\u%04x", c);
            o += b;
        } else o += (char)c;
    }
    return o + "\"";
}

struct Engine {
    std::string name, dir;
    bool inkling = false;
    uint32_t ctx = 0;
    std::unique_ptr<QwenGpu> qwen;
    std::unique_ptr<InklingGpu> ink;
    std::unique_ptr<Tokenizer> tok;
    std::set<int32_t> eos;
    std::unordered_map<int32_t, std::string> markers;
};

std::set<int32_t> read_eos(const std::string &dir) {
    const Json g = json_parse_file(dir + "/generation_config.json");
    const Json &e = g.at("eos_token_id");
    std::set<int32_t> ids;
    if (e.kind == Json::Array)
        for (const Json &x : e.arr) ids.insert((int32_t)x.as_int());
    else
        ids.insert((int32_t)e.as_int());
    return ids;
}

void load(Engine &e, const std::string &name, const std::string &dir, uint32_t ctx) {
    const double t0 = now();
    e.qwen.reset();
    e.ink.reset();
    e.name = name, e.dir = dir, e.ctx = ctx;
    const std::string type = json_parse_file(dir + "/config.json").at("model_type").as_string();
    e.inkling = type == "inkling2_loop";
    if (!e.inkling && type != "qwen3_5") METINE_FAIL("serve: %s: model_type %s not supported", dir.c_str(), type.c_str());
    e.tok = std::make_unique<Tokenizer>(dir + "/tokenizer.json");
    e.eos = read_eos(dir);
    e.markers.clear();
    for (const auto &a : e.tok->added) e.markers[a.second] = a.first;
    if (e.inkling) {
        e.ink = std::make_unique<InklingGpu>(dir, ctx);
        e.ink->warmup();
    } else {
        e.qwen = std::make_unique<QwenGpu>(dir, ctx);
        e.qwen->warmup();
    }
    METINE_LOG("serve: model %s (%s) ready in %.2f s, GPU memory %.2f GB", name.c_str(), dir.c_str(), now() - t0,
            (e.inkling ? e.ink->gpu.allocated() : e.qwen->gpu.allocated()) / 1e9);
}

struct Request {
    std::string method, path, body;
};

bool read_request(int fd, Request &r) {
    std::string buf;
    char tmp[65536];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        const ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, (size_t)n);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20) && hdr_end == std::string::npos) return false;
    }
    const std::string head = buf.substr(0, hdr_end);
    const size_t sp1 = head.find(' '), sp2 = head.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    r.method = head.substr(0, sp1);
    r.path = head.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t len = 0;
    for (size_t p = head.find("\r\n"); p != std::string::npos; p = head.find("\r\n", p + 2)) {
        const size_t e = head.find("\r\n", p + 2);
        std::string line = head.substr(p + 2, e == std::string::npos ? std::string::npos : e - p - 2);
        for (size_t i = 0; i < line.size() && line[i] != ':'; i++) line[i] = (char)tolower(line[i]);
        if (line.rfind("content-length:", 0) == 0) len = (size_t)strtoull(line.c_str() + 15, nullptr, 10);
    }
    r.body = buf.substr(hdr_end + 4);
    while (r.body.size() < len) {
        const ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        r.body.append(tmp, (size_t)n);
    }
    return true;
}

bool send_all(int fd, const std::string &s) {
    for (size_t off = 0; off < s.size();) {
        const ssize_t n = send(fd, s.data() + off, s.size() - off, 0);
        if (n <= 0) return false;
        off += (size_t)n;
    }
    return true;
}

void reply(int fd, int code, const std::string &body) {
    const char *status = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" : "Internal Server Error";
    send_all(fd, "HTTP/1.1 " + std::to_string(code) + " " + status + "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                     "\r\nConnection: close\r\n\r\n" + body);
}

std::string error_body(const std::string &msg) { return "{\"error\":{\"message\":" + jstr(msg) + ",\"type\":\"invalid_request_error\"}}"; }

std::string text_of(const Json &c) {
    if (c.kind == Json::String) return c.s;
    if (c.kind == Json::Null) return "";
    if (c.kind != Json::Array) throw std::runtime_error("message content must be a string or an array of text parts");
    std::string out;
    for (const Json &p : c.arr) {
        if (p.at("type").as_string() != "text") throw std::runtime_error("only text content parts are supported");
        out += p.at("text").as_string();
    }
    return out;
}

double opt_num(const Json &j, const char *k, double def) {
    const Json *v = j.find(k);
    return v && v->kind != Json::Null ? v->as_double() : def;
}

struct Split {
    bool reasoning = false, content_started = false;
    std::string reasoning_text, content_text;
};

void chat(int fd, Engine &e, const Json &req, const std::map<std::string, std::string> &models) {
    const Json *mj = req.find("model");
    const std::string want = mj && mj->kind == Json::String ? mj->s : e.name;
    if (want != e.name) {
        auto it = models.find(want);
        if (it == models.end()) throw std::runtime_error("unknown model " + want);
        metine_throw = false;
        load(e, it->first, it->second, e.ctx);
        metine_throw = true;
    }
    std::vector<ChatMessage> msgs;
    for (const Json &m : req.at("messages").arr) {
        const Json *rc = m.find("reasoning_content"), *nm = m.find("name"), *tid = m.find("tool_call_id"), *tcs = m.find("tool_calls");
        Json calls;
        if (tcs && tcs->kind == Json::Array) {
            calls = *tcs;
            for (Json &tc : calls.arr)
                for (auto &kv : tc.obj)
                    if (kv.first == "function")
                        for (auto &f : kv.second.obj)
                            if (f.first == "arguments" && f.second.kind == Json::String) f.second = json_parse(f.second.s);
        }
        const Json *ct = m.find("content");
        msgs.push_back({m.at("role").as_string(), ct ? text_of(*ct) : "", rc && rc->kind == Json::String ? rc->s : "", nm && nm->kind == Json::String ? nm->s : "",
                        tid && tid->kind == Json::String ? tid->s : "", calls});
    }
    const Json *tj = req.find("tools");
    const Json tools = tj && tj->kind == Json::Array ? *tj : Json();
    const Json *ej = req.find("reasoning_effort");
    const std::string effort = ej && ej->kind == Json::String ? ej->s : "";
    std::string text;
    bool thinking = true;
    if (e.inkling) {
        text = render_inkling_chat(msgs, effort, tools);
    } else {
        ChatOptions opt;
        thinking = effort != "none";
        opt.enable_thinking = thinking;
        opt.reasoning_effort = effort.empty() || effort == "none" || effort == "high" ? "xhigh" : effort;
        opt.tools = tools;
        text = render_qwen_chat(msgs, opt);
    }
    const std::vector<int32_t> prompt = e.tok->encode(text);
    const Json *mt = req.find("max_tokens");
    if (!mt || mt->kind == Json::Null) mt = req.find("max_completion_tokens");
    const int64_t mt_v = mt && mt->kind != Json::Null ? mt->as_int() : 2048;
    if (mt_v < 1 || mt_v > (int64_t)e.ctx) throw std::runtime_error("max_tokens must be between 1 and the context " + std::to_string(e.ctx));
    const int max_tokens = (int)mt_v;
    if (prompt.size() + (size_t)max_tokens + 2 * kMtpDraft + 1 > e.ctx)
        throw std::runtime_error("prompt (" + std::to_string(prompt.size()) + " tokens) plus max_tokens exceeds the context " + std::to_string(e.ctx));
    SamplerParams sp;
    sp.temperature = (float)opt_num(req, "temperature", e.inkling || thinking ? 1.0 : 0.7);
    sp.top_p = (float)opt_num(req, "top_p", e.inkling ? 1.0 : thinking ? 0.95 : 0.8);
    sp.top_k = (int)opt_num(req, "top_k", e.inkling ? 0 : 20);
    sp.min_p = (float)opt_num(req, "min_p", 0);
    sp.presence_penalty = (float)opt_num(req, "presence_penalty", e.inkling || thinking ? 0 : 1.5);
    sp.repetition_penalty = (float)opt_num(req, "repetition_penalty", 1);
    const double seed = opt_num(req, "seed", 0);
    if (seed < 0 || seed > 9007199254740992.0 || seed != (double)(uint64_t)seed) throw std::runtime_error("seed must be a non-negative integer");
    sp.seed = (uint64_t)seed;
    if (sp.temperature < 0 || (sp.temperature > 0 && sp.temperature < 1e-3f)) throw std::runtime_error("temperature must be 0 or >= 0.001");
    const Json *sj = req.find("stream");
    const bool stream = sj && sj->kind == Json::Bool && sj->b;
    const Json *so = req.find("stream_options"), *iu = so && so->kind == Json::Object ? so->find("include_usage") : nullptr;
    const bool stream_usage = stream && iu && iu->kind == Json::Bool && iu->b;
    Sampler sampler(sp);
    metine_throw = false;
    const bool greedy = sp.temperature == 0;
    const bool spec = !e.inkling && greedy && e.qwen->has_mtp && sp.presence_penalty == 0 && sp.repetition_penalty == 1;
    std::vector<int32_t> spec_in;
    const double t0 = now();
    const std::vector<int32_t> head(prompt.begin(), prompt.end() - 1);
    int32_t next;
    std::vector<int32_t> pending;
    if (e.inkling) {
        e.ink->reset();
        e.ink->presence = greedy ? sp.presence_penalty : 0.0f;
        e.ink->repetition = greedy ? sp.repetition_penalty : 1.0f;
        if (!head.empty()) e.ink->prefill(head.data(), (uint32_t)head.size());
        next = e.ink->step(prompt.back());
    } else {
        e.qwen->reset();
        if (!head.empty()) e.qwen->prefill(head.data(), (uint32_t)head.size(), spec ? prompt.data() + 1 : nullptr);
        next = 0;
    }
    const std::string id = "chatcmpl-" + std::to_string((long long)(t0 * 1e6));
    const std::string created = std::to_string((long long)time(nullptr));
    bool alive = true;
    if (stream)
        alive = send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
    auto chunk = [&](const std::string &delta, const std::string &finish) {
        return "data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + created + ",\"model\":" + jstr(e.name) +
               ",\"choices\":[{\"index\":0,\"delta\":{" + delta + "},\"finish_reason\":" + (finish.empty() ? "null" : jstr(finish)) + "}]}\n\n";
    };
    if (stream) alive = alive && send_all(fd, chunk("\"role\":\"assistant\"", ""));
    Split sp_out;
    sp_out.reasoning = !e.inkling && thinking;
    bool tool_mode = false, header = false;
    std::string tool_buf;
    std::vector<std::pair<std::string, std::string>> calls;
    auto try_json = [](const std::string &t, Json &out) {
        metine_throw = true;
        try {
            out = json_parse(t);
        } catch (const MetineError &) {
            metine_throw = false;
            return false;
        }
        metine_throw = false;
        return true;
    };
    auto param_type = [&](const std::string &fn, const std::string &param) -> std::string {
        for (const Json &t : tools.arr) {
            const Json *f = t.find("function");
            const Json &d = f ? *f : t;
            const Json *n = d.find("name"), *pp = d.find("parameters");
            if (!n || n->kind != Json::String || n->s != fn || !pp) continue;
            const Json *props = pp->find("properties"), *pr = props ? props->find(param) : nullptr, *ty = pr ? pr->find("type") : nullptr;
            return ty && ty->kind == Json::String ? ty->s : "";
        }
        return "";
    };
    auto end_tool = [&]() {
        bool ok = false;
        if (e.inkling) {
            Json j;
            const Json *n = nullptr, *a = nullptr;
            if (try_json(tool_buf, j) && j.kind == Json::Object && (n = j.find("name")) && n->kind == Json::String && (a = j.find("args")) && a->kind == Json::Object) {
                calls.emplace_back(n->s, json_dump(*a, false, false));
                ok = true;
            }
        } else {
            const size_t f = tool_buf.find("<function="), fe = f == std::string::npos ? f : tool_buf.find('>', f);
            if (fe != std::string::npos) {
                const std::string fn = tool_buf.substr(f + 10, fe - f - 10);
                Json args;
                args.kind = Json::Object;
                ok = true;
                for (size_t p = tool_buf.find("<parameter=", fe); p != std::string::npos; p = tool_buf.find("<parameter=", p + 1)) {
                    const size_t pe = tool_buf.find('>', p), ve = pe == std::string::npos ? pe : tool_buf.find("</parameter>", pe);
                    if (ve == std::string::npos) {
                        ok = false;
                        break;
                    }
                    std::string v = tool_buf.substr(pe + 1, ve - pe - 1);
                    if (!v.empty() && v.front() == '\n') v.erase(0, 1);
                    if (!v.empty() && v.back() == '\n') v.pop_back();
                    const std::string name = tool_buf.substr(p + 11, pe - p - 11);
                    Json val;
                    if (param_type(fn, name) == "string" || !try_json(v, val)) val.kind = Json::String, val.s = v;
                    args.obj.emplace_back(name, val);
                }
                if (ok) calls.emplace_back(fn, json_dump(args, false, false));
            }
        }
        if (!ok) {
            METINE_LOG("serve: unparsable tool call kept as content: %s", tool_buf.c_str());
            sp_out.content_text += tool_buf;
            if (stream) alive = alive && send_all(fd, chunk("\"content\":" + jstr(tool_buf), ""));
        }
        tool_mode = false;
        tool_buf.clear();
    };
    std::string bytes;
    size_t sent = 0;
    int n_out = 0;
    std::string finish = "length";
    int32_t last = prompt.back();
    auto flush_text = [&](bool last_piece) {
        const size_t done = complete_utf8(bytes);
        if (last_piece && done < bytes.size()) {
            METINE_LOG("serve: dropped %zu bytes of an incomplete UTF-8 sequence", bytes.size() - done);
            bytes.resize(done);
        }
        if (done <= sent) return;
        std::string piece = bytes.substr(sent, done - sent);
        sent = done;
        if (tool_mode) {
            tool_buf += piece;
            return;
        }
        if (header) return;
        std::string &dst = sp_out.reasoning ? sp_out.reasoning_text : sp_out.content_text;
        if (!sp_out.reasoning && !sp_out.content_started) {
            const size_t b = piece.find_first_not_of("\n");
            if (b == std::string::npos) return;
            piece = piece.substr(b);
            sp_out.content_started = true;
        }
        dst += piece;
        if (stream) alive = alive && send_all(fd, chunk(std::string(sp_out.reasoning ? "\"reasoning_content\":" : "\"content\":") + jstr(piece), ""));
    };
    while (n_out < max_tokens && alive) {
        int32_t tokid;
        if (e.inkling) {
            tokid = greedy ? next : sampler.sample(e.ink->read_logits());
        } else if (spec) {
            if (pending.empty() && spec_in.empty()) {
                spec_in = e.qwen->greedy_draft(last, kDraftStage);
                pending.assign(1, spec_in[0]);
            } else if (pending.empty()) {
                const QwenGpu::SpecResult &r = e.qwen->spec_step(spec_in, kMtpDraft);
                pending.assign(r.emitted.rbegin(), r.emitted.rend());
                spec_in.assign(1, r.emitted.back());
                spec_in.insert(spec_in.end(), r.drafts.begin(), r.drafts.end());
            }
            tokid = pending.back();
            pending.pop_back();
        } else if (greedy) {
            if (pending.empty()) {
                pending = e.qwen->greedy(last, (uint32_t)std::min(16, max_tokens - n_out), sp.presence_penalty, sp.repetition_penalty);
                std::reverse(pending.begin(), pending.end());
            }
            tokid = pending.back();
            pending.pop_back();
        } else {
            const float *l = e.qwen->forward(last);
            tokid = sampler.sample(std::vector<float>(l, l + e.qwen->cfg.vocab));
        }
        if (e.eos.count(tokid)) {
            finish = "stop";
            break;
        }
        n_out++;
        last = tokid;
        auto mk = e.markers.find(tokid);
        if (mk != e.markers.end()) {
            flush_text(true);
            const std::string &m = mk->second;
            if (m == "<think>" || m == "<|content_thinking|>") sp_out.reasoning = true, header = false;
            else if (m == "</think>" || m == "<|content_text|>") sp_out.reasoning = false, header = false;
            else if (m == "<|message_model|>") header = true;
            else if (m == "<tool_call>" || m == "<|content_invoke_tool_json|>") tool_mode = true, header = false, tool_buf.clear();
            else if (tool_mode && (m == "</tool_call>" || m == "<|end_message|>")) end_tool();
            else if (m == "<|end_message|>") header = false;
        } else {
            e.tok->decode_append(tokid, bytes);
            flush_text(false);
        }
        if (e.inkling && n_out < max_tokens) next = e.ink->step(tokid);
    }
    flush_text(true);
    if (tool_mode) end_tool();
    if (!calls.empty() && finish == "stop") finish = "tool_calls";
    const double t1 = now();
    if (!alive) finish = "client disconnected";
    METINE_LOG("serve: %s prompt %zu tokens, %d generated in %.2f s, finish %s", e.name.c_str(), prompt.size(), n_out, t1 - t0, finish.c_str());
    if (!alive) return;
    const std::string usage = "{\"prompt_tokens\":" + std::to_string(prompt.size()) + ",\"completion_tokens\":" + std::to_string(n_out) +
                              ",\"total_tokens\":" + std::to_string(prompt.size() + n_out) + "}";
    std::string calls_json = "[";
    for (size_t k = 0; k < calls.size(); k++)
        calls_json += std::string(k ? "," : "") + "{" + (stream ? "\"index\":" + std::to_string(k) + "," : "") + "\"id\":\"call_" + id.substr(9) + "_" +
                      std::to_string(k) + "\",\"type\":\"function\",\"function\":{\"name\":" + jstr(calls[k].first) + ",\"arguments\":" + jstr(calls[k].second) + "}}";
    calls_json += "]";
    if (stream) {
        if (!calls.empty()) send_all(fd, chunk("\"tool_calls\":" + calls_json, ""));
        send_all(fd, chunk("", finish));
        if (stream_usage)
            send_all(fd, "data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + created + ",\"model\":" + jstr(e.name) +
                             ",\"choices\":[],\"usage\":" + usage + "}\n\n");
        send_all(fd, "data: [DONE]\n\n");
        return;
    }
    std::string msg = "{\"role\":\"assistant\",\"content\":" + (calls.empty() || !sp_out.content_text.empty() ? jstr(sp_out.content_text) : "null");
    if (!sp_out.reasoning_text.empty()) msg += ",\"reasoning_content\":" + jstr(sp_out.reasoning_text);
    if (!calls.empty()) msg += ",\"tool_calls\":" + calls_json;
    msg += "}";
    reply(fd, 200,
          "{\"id\":\"" + id + "\",\"object\":\"chat.completion\",\"created\":" + created + ",\"model\":" + jstr(e.name) + ",\"choices\":[{\"index\":0,\"message\":" +
              msg + ",\"finish_reason\":" + jstr(finish) + "}],\"usage\":" + usage + "}");
}

}

int serve(const std::map<std::string, std::string> &models, const std::string &first, uint32_t ctx, int port) {
    Engine e;
    load(e, first, models.at(first), ctx);
    const int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) METINE_FAIL("serve: socket: %s", strerror(errno));
    const int on = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(srv, (sockaddr *)&addr, sizeof(addr)) != 0) METINE_FAIL("serve: bind 127.0.0.1:%d: %s", port, strerror(errno));
    if (listen(srv, 16) != 0) METINE_FAIL("serve: listen: %s", strerror(errno));
    METINE_LOG("serve: listening on http://127.0.0.1:%d", port);
    for (;;) {
        const int fd = accept(srv, nullptr, nullptr);
        if (fd < 0 && (errno == ECONNABORTED || errno == EINTR)) {
            METINE_LOG("serve: accept: %s, retrying", strerror(errno));
            continue;
        }
        if (fd < 0) METINE_FAIL("serve: accept: %s", strerror(errno));
        const int nosig = 1;
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
        Request r;
        if (!read_request(fd, r)) {
            METINE_LOG("serve: dropped a malformed or closed request");
            close(fd);
            continue;
        }
        METINE_LOG("serve: %s %s", r.method.c_str(), r.path.c_str());
        if (r.method == "GET" && r.path == "/health") {
            reply(fd, 200, "{\"status\":\"ok\",\"model\":" + jstr(e.name) + "}");
        } else if (r.method == "GET" && r.path == "/v1/models") {
            std::string body = "{\"object\":\"list\",\"data\":[";
            bool comma = false;
            for (const auto &m : models) body += std::string(comma ? "," : "") + "{\"id\":" + jstr(m.first) + ",\"object\":\"model\",\"owned_by\":\"metine\"}", comma = true;
            reply(fd, 200, body + "]}");
        } else if (r.method == "POST" && r.path == "/v1/chat/completions") {
            try {
                metine_throw = true;
                chat(fd, e, json_parse(r.body), models);
            } catch (const std::exception &ex) {
                metine_throw = false;
                METINE_LOG("serve: request rejected: %s", ex.what());
                reply(fd, 400, error_body(ex.what()));
            }
        } else {
            reply(fd, 404, error_body("no route for " + r.method + " " + r.path));
        }
        close(fd);
    }
}
