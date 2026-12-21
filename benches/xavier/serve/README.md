# Serving a single text model on a private LAN

This optional gateway accepts HTTPS on one private IPv4 address. One server
instance serves one model through a local Unix socket. It does not run tools.
Each token holder can consume inference time. Use this only with trusted clients
in one trust domain. For isolation between users, run separate servers.

The supported routes are authenticated GET requests to `/health` and
`/v1/models`, and POST requests to `/v1/responses`, `/v1/responses/input_tokens`
and `/v1/chat/completions`. These are text routes with function tools. The
gateway omits Responses tools that have no matching function representation.
The client still controls permissions. The model listing includes the Codex
catalog and the OpenAI-style data list. The gateway rejects requests larger
than 4 MiB, additional completions, media, unrecognized request options and
client output limits above 16,384 tokens. Set `-max-output-tokens` to a lower
positive limit if needed. Both generation routes default to the gateway limit
and honor the smallest requested limit. This fork lets requests override
the llama-server `--n-predict` default, so set the cap on the gateway itself.
Four POST requests can be in flight. Use a single llama-server slot for a
single-user Xavier.

Health checks time out after 15 seconds. Model requests have 30 minutes for
response headers and one hour overall. A client disconnect closes the
request to the Unix socket. Treat a stream ending without its terminal event
as interrupted. Check which tools ran before retrying an interrupted turn.
On shutdown the gateway allows 20 seconds to drain active requests.

## Build and test

```sh
go test -race ./...
go vet ./...
GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go build -trimpath -o glimmer-gateway .
```

Start llama-server on a socket inside a private directory, with the same
model alias as the catalog. Give the gateway a file containing 32 random
bytes encoded as 64 hex characters and a TLS key readable only by its service
account. Use a certificate that covers the DNS name used by clients. Put the
host's public CA certificate on the client, keep the private key on the server
and configure the client to verify the server. Change the placeholder paths
and LAN network in this example.

```sh
./glimmer-gateway -listen 192.168.10.8:8443 -lan 192.168.10.0/24 \
  -socket /run/glimmer/inference.sock -catalog glimmer.json \
  -cert /run/credentials/glimmer/server.pem -key /run/credentials/glimmer/server.key \
  -token-file /run/credentials/glimmer/token
```

Clients need the base URL ending in `/v1` and the bearer token. A successful
model listing verifies the gateway. Check `/health` and a real completion to
verify the model process. To revoke a shared token, replace its file with a
fresh private file, restart the gateway and update authorized clients.
Never place keys or prompts in the public results.
