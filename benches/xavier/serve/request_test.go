package main

import (
	"bytes"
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
		raw, err := prepare([]byte(`{"model":"glimmer","input":`+input+`,"tools":null}`), "glimmer", path, maxGenerated)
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
		if _, err := prepare([]byte(`{"model":"glimmer",`+tc[1]+"}"), "glimmer", tc[0], maxGenerated); err == nil {
			t.Fatal(tc)
		}
	}
}

func TestOutputLimits(t *testing.T) {
	for _, endpoint := range []struct{ path, limit string }{
		{"/v1/responses", "max_output_tokens"},
		{"/v1/chat/completions", "max_completion_tokens"},
		{"/v1/responses/input_tokens", ""},
	} {
		for _, tc := range []struct {
			limits    string
			max, want int
		}{
			{"", maxGenerated, 16384},
			{"", 512, 512},
			{`,"max_tokens":7`, 512, 7},
			{`,"max_completion_tokens":9`, 512, 9},
			{`,"max_output_tokens":512`, 512, 512},
			{`,"max_tokens":31,"max_output_tokens":17,"max_completion_tokens":25`, 512, 17},
			{`,"max_tokens":-1`, 512, 0},
			{`,"max_tokens":"2"`, 512, 0},
			{`,"max_completion_tokens":3.5`, 512, 0},
			{`,"max_output_tokens":0`, 512, 0},
			{`,"max_tokens":513,"max_completion_tokens":4`, 512, 0},
			{`,"max_output_tokens":16385`, maxGenerated, 0},
		} {
			input := `"input":"hello"`
			if endpoint.path == "/v1/chat/completions" {
				input = `"messages":[{"role":"user","content":"hello"}]`
			}
			raw, err := prepare([]byte(`{"model":"glimmer",`+input+tc.limits+"}"), "glimmer", endpoint.path, tc.max)
			if tc.want == 0 {
				if err == nil {
					t.Fatal("accepted invalid output limit", endpoint, tc)
				}
				continue
			}
			var got map[string]any
			if err != nil || json.Unmarshal(raw, &got) != nil {
				t.Fatal(endpoint, tc, err)
			}
			for _, k := range []string{"max_tokens", "max_output_tokens", "max_completion_tokens"} {
				v, ok := got[k]
				if ok != (k == endpoint.limit) || ok && v != float64(tc.want) {
					t.Fatal(endpoint, tc, k, v)
				}
			}
		}
	}
}

func TestRequestFidelity(t *testing.T) {
	// A schema enum can include an integer that is not representable in a float64.
	const request = `{"model":"glimmer","input":"x","n":1.0,"max_tokens":1e2,"tools":[{"type":"function","name":"test","parameters":{"type":"object","properties":{"id":{"type":"integer","enum":[9007199254740993]}}}}]}`
	raw, err := prepare([]byte(request+"\n"), "glimmer", "/v1/responses", maxGenerated)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(raw, []byte(`"enum":[9007199254740993]`)) || !bytes.Contains(raw, []byte(`"max_output_tokens":100`)) {
		t.Error("numeric field changed")
	}
	for _, bad := range []string{
		request + `{}`, request + `null`, request + " trailing",
		`{"model":"glimmer","input":"` + "\xff" + `"}`,
	} {
		if _, err := prepare([]byte(bad), "glimmer", "/v1/responses", maxGenerated); err == nil {
			t.Error("accepted malformed JSON text")
		}
	}
}
