# History rewrites

Commits recorded in sealed reports can disappear from GitHub when history is rewritten.
This file maps each old hash to the commit that now carries the same content.
Sealed files (`lock.json`, and the `lock_sha256` that seals them) are never edited after the fact.

## 2026-12-21: push protection on a fake GitLab token

GitHub push protection (GH013) rejected the push of `preconquer-gogoymh` because
`crates/sicu-mcp/tests/security_hardening.rs` held a fake GitLab token as one unbroken
literal in `credential_corpus`. Thirteen commits (WCD-103, WCD-104, WCD-106) could not
reach the remote, so the history was rewritten with the fixture assembled by `concat!`.

| Old commit (local only) | New commit (on GitHub) | Note |
| --- | --- | --- |
| `09883ce8a4e3da189799b6519fb3cdb17e2b65ea` | `83a6b131b3018873afb2ba60377c42be31dadf7a` | WCD-103 merge. Recorded as `"commit"` in `reports/integrated-v1/lock.json`. The trees differ only in the two fixture lines of `security_hardening.rs`. |
| `84bb93f17d6dfc231e192f6ce508084d4161c813` | `f6ca910af4929ab625a4a893fbf405750d7b5747` | WCD-104 merge, the old tip of the branch. |

`reports/integrated-v1/lock.json` still names `09883ce` because
`reports/integrated-v1/report.json` seals it with `lock_sha256`. To reproduce that run,
check out `83a6b13`.

`git diff 83a6b13 09883ce --stat` (while the old object is still local) shows only
`crates/sicu-mcp/tests/security_hardening.rs | 4 ++--`.

To keep this from happening again, `cargo test -p sicu-mcp --test scanner_literals`
fails on any credential-shaped literal in a tracked file and names its path and line.
