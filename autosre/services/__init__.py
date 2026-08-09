"""Non-LLM auxiliary services managed alongside autosre's vLLM stack.

`backends/` is reserved for components that serve `/v1/chat/completions`.
Everything else that participates in the `autosre start` / `autosre stop`
lifecycle (browserless, future TLS proxies, etc.) lives here.
"""
