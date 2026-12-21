package main

import (
	"bufio"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func testGateway(h http.Handler) *gateway {
	return &gateway{subnet: netip.MustParsePrefix("192.168.23.0/24"),
		auth: []byte("Bearer test"), model: "glimmer", maxOutput: maxGenerated, catalog: []byte(`{"models":[]}`), forward: h, slots: make(chan struct{}, 1)}
}
func request(method, path, body string) *http.Request {
	r := httptest.NewRequest(method, path, strings.NewReader(body))
	r.RemoteAddr = "192.168.23.42:40001"
	r.Header.Set("Authorization", "Bearer test")
	r.Header.Set("Content-Type", "application/json")
	return r
}
func TestTokenAndBind(t *testing.T) {
	path := filepath.Join(t.TempDir(), "key")
	for _, v := range []string{"", "short", strings.Repeat("k", 64), strings.Repeat("9f", 32) + "\n"} {
		if err := os.WriteFile(path, []byte(v), 0600); err != nil {
			t.Fatal(err)
		}
		_, err := loadKey(path)
		if (err == nil) != (len(v) == 65) {
			t.Fatal("unexpected key validation")
		}
	}
	for _, pair := range [][2]string{
		{"0.0.0.0:8443", "0.0.0.0/0"}, {"[::]:8443", "::/0"},
		{"10.0.0.1:8443", "10.0.0.0/8"}, {"192.168.1.21:8443", "192.168.2.0/24"},
		{"192.168.0.1:80", "192.168.0.0/24"}, {"203.0.113.2:8443", "203.0.113.0/24"}} {
		if _, err := route(pair[0], pair[1]); err == nil {
			t.Fatal(pair)
		}
	}
	if _, err := route("192.168.23.40:8443", "192.168.23.0/24"); err != nil {
		t.Fatal(err)
	}
}

func TestRejectedRequestsStayLocal(t *testing.T) {
	g := testGateway(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { t.Fatal("rejected request forwarded") }))
	const path = "/v1/responses"
	const text = `{"model":"glimmer","input":"hello"}`
	for _, tc := range []struct {
		method, path, body, change string
		status                     int
	}{
		{"GET", "/v1/models", "", "missing", 401}, {"GET", "/health", "", "bad", 401},
		{"POST", path, text, "twice", 401}, {"POST", path, text, "origin", 403},
		{"POST", path, text, "forwarded", 403}, {"POST", "/v1/%72esponses", text, "", 403},
		{"POST", "/slots", text, "", 404}, {"POST", "/completion", text, "", 404},
		{"GET", "/props", "", "", 404}, {"POST", "/v1/responses/compact", text, "", 404},
		{"POST", path, text, "type", 415}, {"POST", path, text, "gzip", 415},
		{"POST", path, text, "busy", 429}, {"POST", path, strings.Repeat("x", maxRequest+1), "", 413},
		{"POST", path, `{"model":"other","input":"hi"}`, "", 400},
		{"POST", path, `{"model":"glimmer","input":"hello","lora":[]}`, "", 400},
		{"POST", path, `{"model":"glimmer","input":"hello","n":2}`, "", 400},
		{"POST", path, `{"model":"glimmer","input":"hello","max_output_tokens":0}`, "", 400},
		{"POST", path, `{"model":"glimmer","input":[{"role":"user","content":[{"type":"input_image","image_url":"https://example.invalid"}]}]}`, "", 400},
		{"POST", path, `{"model":"glimmer","input":[{"type":"function_call_output","output":[{"type":"input_file"}]}]}`, "", 400},
		{"POST", path, `{"model":"glimmer","input":"hello","tools":{"x":1}}`, "", 400},
	} {
		r := request(tc.method, tc.path, tc.body)
		switch tc.change {
		case "missing":
			r.Header.Del("Authorization")
		case "bad":
			r.Header.Set("Authorization", "Bearer wrong")
		case "twice":
			r.Header.Add("Authorization", "Bearer wrong")
		case "origin":
			r.Header.Add("Origin", "https://example.invalid")
		case "forwarded":
			r.RemoteAddr = "192.168.1.1:443"
			r.Header.Set("X-Forwarded-For", "192.168.23.42")
		case "type":
			r.Header.Set("Content-Type", "text/plain")
		case "gzip":
			r.Header.Set("Content-Encoding", "gzip")
		case "busy":
			g.slots <- struct{}{}
		}
		w := httptest.NewRecorder()
		g.ServeHTTP(w, r)
		if tc.change == "busy" {
			<-g.slots
		}
		if w.Code != tc.status || strings.Contains(w.Body.String(), "Bearer test") || !json.Valid(w.Body.Bytes()) {
			t.Fatalf("failed %s %s: %d", tc.path, tc.change, w.Code)
		}
	}
}

func TestConversation(t *testing.T) {
	for _, tc := range [][2]string{
		{"/v1/responses", `{"model":"glimmer","stream":true,"input":[{"role":"developer","content":"Text only."},{"type":"message","role":"user","content":[{"type":"input_text","text":"run tests"}]},{"type":"function_call","name":"shell_command","arguments":"{}","call_id":"1"},{"type":"function_call_output","output":"done","call_id":"1"}],"tools":[{"type":"function","name":"shell_command"},{"type":"namespace","name":"extra"}],"include":[],"client_metadata":{"run":123}}`},
		{"/v1/chat/completions", `{"model":"glimmer","messages":[{"role":"user","content":"hello"}],"tools":[{"type":"function","function":{"name":"f"}}]}`},
	} {
		raw, err := prepare([]byte(tc[1]), "glimmer", tc[0], maxGenerated)
		if err != nil {
			t.Fatal(err)
		}
		var obj map[string]any
		if json.Unmarshal(raw, &obj) != nil || len(obj["tools"].([]any)) != 1 || obj["client_metadata"] != nil {
			t.Fatal("incorrect request projection")
		}
	}
}

func TestLiveStream(t *testing.T) {
	socket := filepath.Join(t.TempDir(), "upstream.sock")
	l, err := net.Listen("unix", socket)
	if err != nil {
		t.Fatal(err)
	}
	more := make(chan struct{})
	upstream := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		for _, k := range []string{"Authorization", "X-Client", "Cookie", "X-Forwarded-For"} {
			if r.Header.Get(k) != "" {
				t.Error("client header forwarded", k)
			}
		}
		if r.RequestURI != "/v1/responses" || r.Host != "localhost" {
			t.Error("invalid upstream target")
		}
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Set-Cookie", "ignore")
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: first\n\n")
		w.(http.Flusher).Flush()
		select {
		case <-more:
		case <-time.After(3 * time.Second):
			t.Error("buffered response")
		}
		_, _ = io.WriteString(w, "data: last\n\n")
	})}
	go upstream.Serve(l)
	defer upstream.Close()
	g := testGateway(unixBackend(socket))
	s := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.RemoteAddr = "192.168.23.42:40000"
		g.ServeHTTP(w, r)
	}))
	defer s.Close()
	req, err := http.NewRequest(http.MethodPost, s.URL+"/v1/responses?secret=dontpass", strings.NewReader(`{"model":"glimmer","input":"x","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer test")
	req.Header.Set("X-Client", "hidden")
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Cookie", "value")
	resp, err := s.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	reader := bufio.NewReader(resp.Body)
	first, err := reader.ReadString('\n')
	close(more)
	if err != nil || first != "data: first\n" || resp.Header.Get("Set-Cookie") != "" {
		t.Fatal("stream prelude")
	}
	rest, err := io.ReadAll(reader)
	if err != nil || !strings.Contains(string(rest), "data: last") {
		t.Fatal("stream end")
	}
}
