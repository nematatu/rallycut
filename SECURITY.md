# Security Policy

## Privacy & Local Execution Design

- **100% local video processing**: Videos are never uploaded to external servers, and no telemetry or analytics are collected.
- **Verified model download**: On first run (unless `--model` is provided), `rallycut` downloads the YOLOv8n-pose ONNX weights once and verifies the file's SHA-256 checksum before loading it into ONNX Runtime.
- **Safe in-place writes**: `--in-place` renders to a temporary file in the target directory and atomically replaces the destination only after FFmpeg succeeds.

## Supported Versions

Security fixes are applied to the latest release on the `main` branch.

## Reporting a Vulnerability

If you discover a security issue (for example, command-argument handling, unsafe file operations, or dependency supply-chain concerns):

1. Please avoid disclosing exploit details in a public issue before a fix is ready.
2. Report it privately using GitHub's **Security Advisories** ("Report a vulnerability" in the repository Security tab), or contact the repository maintainer directly.
3. Include reproduction steps, affected version/commit, and expected impact. We will acknowledge and respond as quickly as possible.
