#pragma once
#include <string>
#include <vector>

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning;
};

struct ChatOptions {
    bool enable_thinking = true;
    std::string reasoning_effort = "xhigh";
    bool add_generation_prompt = true;
};

std::string render_qwen_chat(const std::vector<ChatMessage> &messages, const ChatOptions &opt);
std::string render_inkling_chat(const std::vector<ChatMessage> &messages, const std::string &effort);
