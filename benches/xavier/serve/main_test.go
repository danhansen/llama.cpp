package main

import (
	"bufio"
	"context"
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

func testUnixGateway(t *testing.T, timeout time.Duration, h http.Handler) *gateway {
	t.Helper()
	socket := filepath.Join(t.TempDir(), "upstream.sock")
	l, err := net.Listen("unix", socket)
	if err != nil {
		t.Fatal(err)
	}
	upstream := &http.Server{Handler: h}
	go upstream.Serve(l)
	t.Cleanup(func() { _ = upstream.Close() })
	return testGateway(unixBackend(socket, timeout))
}

func testTLSStream(t *testing.T, g *gateway, h2 bool) (*http.Client, *http.Request, <-chan struct{}) {
	t.Helper()
	done := make(chan struct{})
	s := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer close(done)
		r.RemoteAddr = "192.168.23.42:40000"
		g.ServeHTTP(w, r)
	}))
	s.EnableHTTP2 = h2
	s.StartTLS()
	t.Cleanup(s.Close)
	client := s.Client()
	client.Timeout = 5 * time.Second
	req, err := http.NewRequest(http.MethodPost, s.URL+"/v1/responses?secret=dontpass", strings.NewReader(`{"model":"glimmer","input":"x","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer test")
	req.Header.Set("Content-Type", "application/json")
	return client, req, done
}

func TestLiveStream(t *testing.T) {
	more := make(chan struct{})
	g := testUnixGateway(t, generationTimeout, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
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
	}))
	client, req, _ := testTLSStream(t, g, false)
	req.Header.Set("X-Client", "hidden")
	req.Header.Set("Cookie", "value")
	resp, err := client.Do(req)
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

func TestStreamTermination(t *testing.T) {
	for _, tc := range []struct {
		name                  string
		http2, header, cancel bool
	}{
		{"cancel", false, true, true},
		{"cancel-h2", true, true, true},
		{"stalled-body", false, true, false},
		{"stalled-headers", false, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			timeout := 500 * time.Millisecond
			if tc.cancel {
				timeout = generationTimeout
			}
			stopped := make(chan struct{})
			g := testUnixGateway(t, timeout, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				if tc.header {
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, "data: first\n\n")
					w.(http.Flusher).Flush()
				}
				select {
				case <-r.Context().Done():
					close(stopped)
				case <-time.After(4 * time.Second):
					t.Error("upstream stayed open")
				}
			}))
			client, req, done := testTLSStream(t, g, tc.http2)
			ctx, cancel := context.WithCancel(req.Context())
			defer cancel()
			res, err := client.Do(req.WithContext(ctx))
			if err != nil {
				t.Fatal(err)
			}
			defer res.Body.Close()
			if tc.http2 && res.ProtoMajor != 2 {
				t.Fatal("expected HTTP/2")
			}
			if tc.header {
				r := bufio.NewReader(res.Body)
				first, err := r.ReadString('\n')
				if err != nil || first != "data: first\n" {
					t.Fatal("missing first event", err)
				}
				if tc.cancel {
					cancel()
				}
				if _, err = io.ReadAll(r); err == nil {
					t.Fatal("incomplete stream appeared successful")
				}
			} else {
				body, err := io.ReadAll(res.Body)
				if err != nil || res.StatusCode != http.StatusGatewayTimeout || !json.Valid(body) {
					t.Fatal("invalid timeout response", res.StatusCode, err)
				}
			}
			for _, ch := range []<-chan struct{}{done, stopped} {
				select {
				case <-ch:
				case <-time.After(2 * time.Second):
					t.Fatal("request not released")
				}
			}
			if len(g.slots) != 0 {
				t.Fatal("leaked request slot")
			}
		})
	}
}

func TestBackendErrors(t *testing.T) {
	for _, tc := range []struct {
		upstream, want int
	}{
		{0, http.StatusServiceUnavailable},
		{http.StatusTemporaryRedirect, http.StatusServiceUnavailable},
		{http.StatusBadRequest, http.StatusBadRequest},
		{http.StatusServiceUnavailable, http.StatusServiceUnavailable},
	} {
		const modelError = `{"error":{"message":"model error"}}`
		var g *gateway
		if tc.upstream == 0 {
			g = testGateway(unixBackend(filepath.Join(t.TempDir(), "missing.sock"), generationTimeout))
		} else {
			g = testUnixGateway(t, generationTimeout, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.Header().Set("Set-Cookie", "ignore")
				w.Header().Set("Location", "/other")
				w.WriteHeader(tc.upstream)
				_, _ = io.WriteString(w, modelError)
			}))
		}
		w := httptest.NewRecorder()
		g.ServeHTTP(w, request("POST", "/v1/responses", `{"model":"glimmer","input":"x"}`))
		if w.Code != tc.want || !json.Valid(w.Body.Bytes()) || len(g.slots) != 0 || w.Header().Get("Location") != "" || w.Header().Get("Set-Cookie") != "" {
			t.Fatal("invalid error response", tc, w.Code)
		}
		if tc.upstream >= 400 {
			if w.Body.String() != modelError {
				t.Fatal("lost model error", tc)
			}
		} else if strings.Contains(w.Body.String(), "missing.sock") || strings.Contains(w.Body.String(), "model error") {
			t.Fatal("unexpected upstream details", tc)
		}
	}
}
