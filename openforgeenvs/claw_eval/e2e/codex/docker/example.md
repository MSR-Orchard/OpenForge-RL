```bash
docker run -it --rm mysandboxacr1769588433.azurecr.io/claweval-claudev1/codex-base:latest bash
```
in that container, execute a task non-interactively with codex exec:
```bash
root@c4bc2bbf4b8d:/app# mkdir -p ~/.codex
root@c4bc2bbf4b8d:/app# cat ~/.codex/config.toml
model = "kimi-k2.5"
model_provider = "vllm"

[model_providers.vllm]
name = "vLLM"
base_url = "http://172.xxx.xxx.xxx:30000/v1"
wire_api = "chat"

[projects."/app"]
trust_level = "trusted"
root@c4bc2bbf4b8d:/app# codex exec "Can you check what is your currently diretcory? After that write a hi.txt to /app/hi.txt" --skip-git-repo-check
OpenAI Codex v0.60.1 (research preview)
--------
workdir: /app
model: kimi-k2.5
provider: vllm
approval: never
sandbox: workspace-write [workdir, /tmp, $TMPDIR]
session id: 019eb9f9-2f3c-7ca1-8ff4-bd3c1b254954
--------
user
Can you check what is your currently diretcory? After that write a hi.txt to /app/hi.txt
mcp startup: no servers
exec
pwd in /app succeeded in 5ms:
/app
exec
bash -lc "echo 'hi' > /app/hi.txt" in /app succeeded in 139ms:

codex
 Current directory is `/app`. Created `/app/hi.txt` with content "hi".
 Current directory is `/app`. Created `/app/hi.txt` with content "hi".
root@c4bc2bbf4b8d:/app# cat /app/hi.txt 
hi
root@c4bc2bbf4b8d:/app# 
```