package main

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestResponsesHistory(t *testing.T) {
	// Replay the item shapes emitted by llama-server's streaming and non-streaming Responses paths.
	const input = `[
      {"role":"user","content":"inspect the file"},
      {"id":"rs_1","type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"Checking."}],"encrypted_content":"","status":"completed"},
      {"id":"msg_1","type":"message","role":"assistant","content":[{"type":"output_text","text":"I will inspect it.","annotations":[],"logprobs":[]}],"status":"completed"},
      {"id":"fc_1","type":"function_call","name":"shell_command","call_id":"call_1","arguments":"{}","status":"completed"},
      {"type":"function_call_output","call_id":"call_1","output":[{"type":"input_text","text":"ok"}]},
      {"role":"user","content":"summarize"}
    ]`
	for _, path := range []string{"/v1/responses", "/v1/responses/input_tokens"} {
		raw, err := prepare([]byte(`{"model":"glimmer","input":`+input+`,"tools":null}`), "glimmer", path)
		if err != nil {
			t.Fatal(path, err)
		}
		var got map[string]any
		var expected []any
		if json.Unmarshal(raw, &got) != nil || json.Unmarshal([]byte(input), &expected) != nil || !reflect.DeepEqual(got["input"], expected) {
			t.Fatal("conversation history changed", path)
		}
		if _, ok := got["tools"]; ok {
			t.Fatal("llama-server requires tools to be omitted or an array")
		}
	}
}

func TestTextInput(t *testing.T) {
	for _, tc := range [][2]string{
		{"/v1/responses", `"input":{"role":"user","content":"x"}`},
		{"/v1/responses", `"input":"hello","instructions":[{"type":"input_image"}]`},
		{"/v1/responses", `"input":[{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":[{"type":"input_image"}]}]}]`},
		{"/v1/responses/input_tokens", `"input":[{"type":"reasoning","summary":[{"type":"input_file"}],"content":[{"type":"reasoning_text","text":"ok"}]}]`},
		{"/v1/chat/completions", `"messages":"hello"`},
		{"/v1/chat/completions", `"messages":[null]`},
		{"/v1/chat/completions", `"messages":[{"role":"user","content":[{"type":"image_url"}]}]`},
	} {
		if _, err := prepare([]byte(`{"model":"glimmer",`+tc[1]+"}"), "glimmer", tc[0]); err == nil {
			t.Fatal(tc)
		}
	}
}
