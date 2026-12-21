// glimmer-gateway publishes a text-only llama-server Unix socket on a private IPv4 LAN.
// Model execution and tool execution remain in llama-server and the client respectively.
package main

import (
	"bytes"
	"context"
	"crypto/subtle"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"io"
	"log"
	"mime"
	"net"
	"net/http"
	"net/http/httputil"
	"net/netip"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"
)

const maxRequest = 4 << 20
const maxGenerated = 16384
const generationTimeout = time.Hour

type gateway struct {
	subnet    netip.Prefix
	auth      []byte
	model     string
	maxOutput int
	catalog   []byte
	forward   http.Handler
	slots     chan struct{}
}

func loadKey(path string) ([]byte, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	b = bytes.TrimSpace(b)
	if len(b) != 64 {
		return nil, errors.New("a 256-bit hex token is required")
	}
	if _, err := hex.DecodeString(string(b)); err != nil {
		return nil, errors.New("invalid token format")
	}
	return append([]byte("Bearer "), b...), nil
}

func route(address, network string) (netip.Prefix, error) {
	ap, err := netip.ParseAddrPort(address)
	if err != nil || !ap.Addr().Is4() || !ap.Addr().IsPrivate() || ap.Port() < 1024 {
		return netip.Prefix{}, errors.New("bind to a specific private IPv4 address and unprivileged port")
	}
	n, err := netip.ParsePrefix(network)
	if err != nil || n != n.Masked() || n.Bits() < 16 || !n.Contains(ap.Addr()) || !n.Addr().IsPrivate() {
		return netip.Prefix{}, errors.New("use a private IPv4 source subnet of /16 or narrower containing the listener")
	}
	return n, nil
}

func unixBackend(socket string, timeout time.Duration) http.Handler {
	target := &url.URL{Scheme: "http", Host: "localhost"}
	transport := &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return (&net.Dialer{Timeout: 5 * time.Second}).DialContext(ctx, "unix", socket)
		},
		DisableCompression:    true,
		MaxConnsPerHost:       8,
		IdleConnTimeout:       30 * time.Second,
		ResponseHeaderTimeout: 30 * time.Minute,
	}
	proxy := &httputil.ReverseProxy{
		Transport: transport, FlushInterval: -1,
		Rewrite: func(req *httputil.ProxyRequest) {
			req.SetURL(target)
			// Never pass client credentials, identity, cookies, or proxy headers.
			req.Out.Header = make(http.Header)
			req.Out.Header.Set("Accept", "application/json, text/event-stream")
			if req.Out.Method == http.MethodPost {
				req.Out.Header.Set("Content-Type", "application/json")
			}
			req.Out.Trailer = nil
			req.Out.URL.RawQuery = ""
		},
		ModifyResponse: func(resp *http.Response) error {
			if resp.StatusCode >= 300 && resp.StatusCode < 400 {
				return errors.New("unexpected upstream redirect")
			}
			contentType := resp.Header.Get("Content-Type")
			resp.Header = make(http.Header)
			resp.Header.Set("Content-Type", contentType)
			resp.Trailer = nil
			return nil
		},
		ErrorLog: log.New(io.Discard, "", 0),
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			switch {
			case errors.Is(r.Context().Err(), context.Canceled):
				// The client is gone.
			case errors.Is(err, context.DeadlineExceeded), errors.Is(r.Context().Err(), context.DeadlineExceeded):
				fail(w, http.StatusGatewayTimeout, "Model timed out")
			default:
				fail(w, http.StatusServiceUnavailable, "Model unavailable")
			}
		},
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Header and write deadlines cannot interrupt a stalled read from an open SSE body.
		limit := timeout
		if r.URL.Path == "/health" {
			limit = min(limit, 15*time.Second)
		}
		ctx, cancel := context.WithTimeout(r.Context(), limit)
		defer cancel()
		proxy.ServeHTTP(w, r.WithContext(ctx))
	})
}

func fail(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"message": msg, "code": code}})
}

func (g *gateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	client, err := netip.ParseAddrPort(r.RemoteAddr)
	if err != nil || !g.subnet.Contains(client.Addr()) || r.URL.IsAbs() || r.URL.RawPath != "" ||
		r.Header.Get("Origin") != "" || r.Header.Get("Upgrade") != "" {
		fail(w, 403, "Forbidden")
		return
	}
	if len(r.Header.Values("Authorization")) != 1 || subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), g.auth) != 1 {
		w.Header().Set("WWW-Authenticate", "Bearer")
		fail(w, 401, "Bearer token required")
		return
	}
	if r.Method == http.MethodGet && r.ContentLength == 0 {
		switch r.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(g.catalog)
			return
		case "/health":
			g.forward.ServeHTTP(w, r)
			return
		}
	}
	if r.Method != http.MethodPost || (r.URL.Path != "/v1/responses" && r.URL.Path != "/v1/chat/completions" &&
		r.URL.Path != "/v1/responses/input_tokens") {
		fail(w, 404, "Endpoint unavailable")
		return
	}
	typ, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || typ != "application/json" || r.Header.Get("Content-Encoding") != "" {
		fail(w, 415, "Expected uncompressed JSON")
		return
	}
	select {
	case g.slots <- struct{}{}:
		defer func() { <-g.slots }()
	default:
		w.Header().Set("Retry-After", "5")
		fail(w, 429, "Model queue full")
		return
	}
	raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxRequest))
	if err != nil {
		fail(w, 413, "Cannot read request within size limit")
		return
	}
	payload, err := prepare(raw, g.model, r.URL.Path, g.maxOutput)
	if err != nil {
		fail(w, 400, err.Error())
		return
	}
	r.Body = io.NopCloser(bytes.NewReader(payload))
	r.ContentLength = int64(len(payload))
	r.GetBody = nil
	r.TransferEncoding = nil
	g.forward.ServeHTTP(w, r)
}

func serve() error {
	listen := flag.String("listen", "", "private IPv4:port")
	lan := flag.String("lan", "", "permitted IPv4 network")
	socket := flag.String("socket", "", "absolute path to private llama-server socket")
	token := flag.String("token-file", "", "file containing a 256-bit bearer key in hex")
	key := flag.String("key", "", "TLS private key file")
	cert := flag.String("cert", "", "server certificate file")
	catalog := flag.String("catalog", "", "Codex catalog with a single model")
	maxOutput := flag.Int("max-output-tokens", maxGenerated, "default and maximum generated tokens per request")
	flag.Parse()
	if *maxOutput < 1 || *maxOutput > maxGenerated {
		return errors.New("max-output-tokens must be between 1 and 16384")
	}
	subnet, err := route(*listen, *lan)
	if err != nil {
		return err
	}
	if !filepath.IsAbs(*socket) {
		return errors.New("absolute Unix socket required")
	}
	auth, err := loadKey(*token)
	if err != nil {
		return err
	}
	models, err := os.ReadFile(*catalog)
	if err != nil {
		return err
	}
	var list struct{ Models []struct{ Slug string } }
	if json.Unmarshal(models, &list) != nil || len(list.Models) != 1 || list.Models[0].Slug == "" {
		return errors.New("expected a single named model")
	}
	name := list.Models[0].Slug
	var body map[string]any
	if err := json.Unmarshal(models, &body); err != nil {
		return err
	}
	body["object"] = "list"
	body["data"] = []any{map[string]any{"id": name, "object": "model", "created": 0, "owned_by": "local"}}
	data, err := json.Marshal(body)
	if err != nil {
		return err
	}
	g := &gateway{
		subnet: subnet, auth: auth, model: name, catalog: data,
		maxOutput: *maxOutput, forward: unixBackend(*socket, generationTimeout), slots: make(chan struct{}, 4),
	}
	server := &http.Server{
		Addr: *listen, Handler: g,
		ReadHeaderTimeout: 8 * time.Second, ReadTimeout: 60 * time.Second,
		IdleTimeout: 75 * time.Second, WriteTimeout: generationTimeout, MaxHeaderBytes: 32 << 10,
		TLSConfig: &tls.Config{MinVersion: tls.VersionTLS12},
		// Invalid requests must not log arbitrary credentials or query strings.
		ErrorLog: log.New(io.Discard, "", 0),
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, os.Interrupt)
	defer stop()
	closed := make(chan struct{})
	go func() {
		defer close(closed)
		<-ctx.Done()
		drain, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		if server.Shutdown(drain) != nil {
			_ = server.Close()
		}
	}()
	log.Printf("Serving %s over HTTPS at %s, source subnet %s", name, *listen, subnet)
	if err := server.ListenAndServeTLS(*cert, *key); !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	<-closed
	return nil
}

func main() {
	if err := serve(); err != nil {
		log.Fatal("gateway: ", err)
	}
}
