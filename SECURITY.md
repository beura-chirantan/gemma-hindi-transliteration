# Security checks

Keep Hugging Face tokens in the runtime secret store. Never paste tokens into notebooks, issue reports or logs. If a credential is exposed, revoke it at the provider before cleaning up the repository.

## Local checks

Use Python 3.12 in a separate environment outside the checkout and [Gitleaks 8.30.1](https://github.com/gitleaks/gitleaks/releases/tag/v8.30.1) on PATH. Verify the release checksum before installing.

```bash
python3 -m pip install semgrep==1.190.0 pip-audit==2.10.1
bash scripts/security.sh
```

- Gitleaks checks local Git history and staged changes with secrets redacted. Fetch full history first if using a shallow clone.
- Semgrep downloads the Python ruleset and scans locally with metrics disabled. Error-level findings and scan failures fail the check. Notebook JSON requires separate review.
- pip-audit checks exact dependency pins against public advisories. It skips version ranges and transitive dependencies. To check the actual installed versions, run `pip-audit` inside a trusted, fully installed runtime.
- Dependabot configuration requests weekly dependency and action reviews. Repository branch restrictions may prevent automated PR creation. Review alerts directly as well.

The original experiments used Transformers 5.24.1. The installation pin moves to 5.25.0 for [GHSA-p9cj-vqc4-6qf6](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6). The demo uses Gradio and does not invoke the affected Transformers serve command. Verify inference before updating a hosted deployment pinned to an older revision.
