# AGENTS.md

## Security Hard Rules

- Never read, print, cat, echo, or otherwise expose secrets from `.env` or secret files.
- Treat the following as secret-bearing and do not display contents: `.env*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `id_rsa*`, `credentials*`, `secrets*`.
- Never include tokens, API keys, passwords, private keys, cookies, or auth headers in terminal output, logs, diffs, or responses.
- If configuration validation is needed, report only whether required variables are present or missing. Do not show values.
- If a command might print secrets, do not run it. Use a masked/safe alternative.

## Safe Config Validation Pattern

- Allowed output format: `VAR_NAME=SET` or `VAR_NAME=MISSING`.
- Do not output any part of actual secret values.

## Incident Rule

- If any secret is accidentally exposed, stop and instruct immediate key rotation for affected credentials.
