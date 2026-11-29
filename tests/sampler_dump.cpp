#include "../src/json.h"
#include "../src/sampler.h"

#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>

int main() {
    std::string in((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    Json req = json_parse(in);
    for (const Json &c : req.at("cases").arr) {
        SamplerParams p;
        p.temperature = (float)c.at("temperature").as_double();
        p.top_k = (int)c.at("top_k").as_int();
        p.top_p = (float)c.at("top_p").as_double();
        p.min_p = (float)c.at("min_p").as_double();
        p.presence_penalty = (float)c.at("presence").as_double();
        p.repetition_penalty = (float)c.at("repeat").as_double();
        Sampler s(p);
        for (const Json &id : c.at("seen").arr) s.seen.push_back((int32_t)id.as_int());
        std::vector<float> logits;
        for (const Json &v : c.at("logits").arr) logits.push_back((float)v.as_double());
        std::vector<Candidate> d = s.distribution(logits);
        std::string o = "{\"ids\":[", ps = "],\"p\":[", picks = "],\"picks\":[";
        for (size_t k = 0; k < d.size(); k++) {
            o += (k ? "," : "") + std::to_string(d[k].id);
            char b[32];
            snprintf(b, sizeof(b), "%s%.9g", k ? "," : "", d[k].p);
            ps += b;
        }
        size_t n = 0;
        for (const Json &u : c.at("u").arr) picks += (n++ ? "," : "") + std::to_string(s.pick(d, u.as_double()));
        std::string full;
        if (s.untruncated()) {
            full = ",\"full\":{";
            const std::vector<Candidate> f = s.full_distribution(logits);
            for (size_t k = 0; k < f.size(); k++) {
                char b[48];
                snprintf(b, sizeof(b), "%s\"%d\":%.9g", k ? "," : "", f[k].id, f[k].p);
                full += b;
            }
            full += "}";
        }
        printf("%s%s%s]%s}\n", o.c_str(), ps.c_str(), picks.c_str(), full.c_str());
    }
    return 0;
}
