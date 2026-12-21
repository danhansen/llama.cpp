package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"unicode/utf8"
)

// Only expose text inference. In particular, exclude llama.cpp extensions
// for prompts, model configuration, logging, media loading and named slots.
func checkInput(value any, chat bool) bool {
	if _, ok := value.(string); ok {
		return !chat
	}
	items, ok := value.([]any)
	if !ok {
		return false
	}
	for _, item := range items {
		if _, ok := item.(map[string]any); !ok || !checkText(item, 1) {
			return false
		}
	}
	return true
}

func checkText(value any, depth int) bool {
	if depth > 8 {
		return false
	}
	switch x := value.(type) {
	case nil, string:
		return true
	case []any:
		for _, item := range x {
			if !checkText(item, depth+1) {
				return false
			}
		}
		return true
	case map[string]any:
		kind, ok := x["type"].(string)
		if !ok && x["type"] != nil {
			return false
		}
		switch kind {
		case "", "message", "function_call", "function_call_output", "reasoning", "reasoning_text", "summary_text", "input_text", "text", "output_text", "refusal":
		default:
			return false
		}
		for _, key := range []string{"content", "output", "text", "summary"} {
			if !checkText(x[key], depth+1) {
				return false
			}
		}
		for _, key := range []string{"image_url", "audio", "input_audio", "file", "file_id", "video_url"} {
			if _, exists := x[key]; exists {
				return false
			}
		}
		return true
	}
	return false
}

func boundedCount(v any, max int) (int, bool) {
	number, ok := v.(json.Number)
	if !ok {
		return 0, false
	}
	n, err := number.Float64()
	if err != nil || n < 1 || n > float64(max) || n != float64(int(n)) {
		return 0, false
	}
	return int(n), true
}

func prepare(raw []byte, model, path string, maxOutput int) ([]byte, error) {
	var in map[string]any
	dec := json.NewDecoder(bytes.NewReader(raw))
	// Preserve integers in tool and response schemas beyond float64 precision.
	dec.UseNumber()
	if !utf8.Valid(raw) || dec.Decode(&in) != nil || in == nil || dec.Decode(new(json.RawMessage)) != io.EOF {
		return nil, errors.New("invalid JSON object")
	}
	if in["model"] != model {
		return nil, errors.New("unknown model")
	}
	chat := path == "/v1/chat/completions"
	input := "input"
	if chat {
		input = "messages"
	}
	if !checkInput(in[input], chat) {
		return nil, errors.New("text input required")
	}
	if _, ok := in["instructions"].(string); !ok && in["instructions"] != nil {
		return nil, errors.New("text instructions required")
	}
	limit := maxOutput
	for k, v := range in {
		if k == input {
			continue
		}
		switch k {
		case "model", "stream", "stream_options", "tools", "tool_choice", "parallel_tool_calls",
			"temperature", "top_p", "seed", "stop", "presence_penalty", "frequency_penalty",
			"reasoning", "reasoning_effort", "instructions", "response_format", "text":
		case "n":
			if _, ok := boundedCount(v, 1); !ok {
				return nil, errors.New("only one completion supported")
			}
			in[k] = 1
		case "max_tokens", "max_output_tokens", "max_completion_tokens":
			n, ok := boundedCount(v, maxOutput)
			if !ok {
				return nil, errors.New("output token limit outside allowed range")
			}
			limit = min(limit, n)
			delete(in, k)
		case "store", "include", "prompt_cache_key", "prompt_cache_retention", "client_metadata", "metadata",
			"service_tier", "user", "safety_identifier", "truncation":
			// A local stateless request has no account or remote response store.
			delete(in, k)
		default:
			return nil, errors.New("unsupported option")
		}
	}
	if v := in["tools"]; v == nil {
		// The Responses converter accepts an omitted tools field or an array.
		delete(in, "tools")
	} else {
		tools, ok := v.([]any)
		if !ok || len(tools) > 256 {
			return nil, errors.New("invalid tool list")
		}
		available := make([]any, 0, len(tools))
		for _, entry := range tools {
			tool, ok := entry.(map[string]any)
			if !ok {
				return nil, errors.New("invalid tool descriptor")
			}
			if tool["type"] == "function" {
				available = append(available, tool)
			} else if chat {
				return nil, errors.New("only function tools supported")
			}
		}
		// llama-server also filters unsupported Responses tools. Preserve
		// the function descriptors, including the client's own permissions.
		in["tools"] = available
	}
	// The two endpoints recognize different aliases and precedence rules.
	// Forward one unambiguous limit even when the client supplied none.
	switch path {
	case "/v1/chat/completions":
		in["max_completion_tokens"] = limit
	case "/v1/responses":
		in["max_output_tokens"] = limit
	}
	out, err := json.Marshal(in)
	if err != nil {
		return nil, errors.New("invalid request")
	}
	return out, nil
}
