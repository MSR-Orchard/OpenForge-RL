# Port forwarding (GPU clusters without public ports)

During RL training, the sandboxes call the recording proxy that veRL runs on
the GPU host (port **12691**, set by `third_party/verl.patch`). The training
scripts advertise that endpoint to the sandboxes via
`OPFORGE_VLLM_PROXY_PUBLIC_IP` / `OPFORGE_VLLM_PROXY_PUBLIC_PORT` — so whatever
address those point at must be reachable *from the sandbox network*.

Many GPU clusters cannot expose ports publicly. If yours can't, relay the port
through any machine that has a public IP using either recipe below, then set
`OPFORGE_VLLM_PROXY_PUBLIC_IP/PORT` in the training script to the relay's IP and
exposed port. (The same recipes apply to the standalone inference proxy — see
`examples/inference/README.md` — just substitute its port.)

## Option A — SSH remote forwarding

```bash
# expose local 12691 as <public-port> on the relay
ssh -i <your-key>.pem \
  -N -R 0.0.0.0:<public-port>:127.0.0.1:12691 <user>@<relay-host> \
  -o ServerAliveInterval=60 -o ServerAliveCountMax=3 -o TCPKeepAlive=yes
```

For the `0.0.0.0` bind to work, the relay's `sshd_config` needs
`GatewayPorts yes` (or `clientspecified`).

## Option B — FRP (auto-reconnects; better for long training runs)

Run [frps](https://github.com/fatedier/frp) on the relay (control port 10002
in this example), then on the GPU host:

```bash
curl -L -o frp.tar.gz https://github.com/fatedier/frp/releases/download/v0.61.1/frp_0.61.1_linux_amd64.tar.gz
tar -xzf frp.tar.gz && cp frp_0.61.1_linux_amd64/frpc . && chmod +x ./frpc
./frpc -c frpc.toml
```

`frpc.toml` — exposes local 12691 as 30002 on the relay:

```toml
serverAddr = "<relay-host>"
serverPort = 10002

auth.method = "token"
auth.token = "REPLACE_WITH_A_LONG_RANDOM_TOKEN"

[[proxies]]
name = "verl-proxy"
type = "tcp"
localIP = "127.0.0.1"
localPort = 12691
remotePort = 30002
```

Then in the training script: `OPFORGE_VLLM_PROXY_PUBLIC_IP=<relay-ip>` and
`OPFORGE_VLLM_PROXY_PUBLIC_PORT=30002`.
