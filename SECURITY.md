# Security Policy

## Supported versions

The `0.1.x` early preview line is the only supported release series while
Threadline is in public preview. Security fixes land on `main` and ship in the
next patch release when practical.

## Reporting a vulnerability

Please **do not** open a public GitHub issue for security reports.

Email **juan.cubeddu@gmail.com** with:

- a description of the issue and its impact
- steps to reproduce, or a proof of concept if you have one
- affected versions or commit SHAs if known

You should receive an acknowledgment within a few business days. Please give us
a reasonable window to investigate and ship a fix before any public disclosure.

## Scope notes

Threadline is a local runtime. Reports that involve leaked credentials, unsafe
deserialization of untrusted session state, path traversal around `--data-dir`,
or unintended exposure of redacted keys are in scope. Issues that require a
caller to already have local filesystem access to the data directory are usually
out of scope unless they escalate privilege beyond that access.

Never commit `.env` files, API keys, or provider credentials to this repository.
