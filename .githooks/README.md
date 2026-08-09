# autosre git hooks (committed, opt-in)

Lives in the repo so every checkout shares the same hooks. Enable per checkout
once:

```
git config core.hooksPath .githooks
```

## `pre-push`

Runs on every push and does two things:

1. **CI parity gate.** Runs the exact lanes from `.github/workflows/ci.yml`
   (`ruff check`, `ruff format --check`, `mypy autosre/`, `pytest tests/
   --ignore=tests/integration -q`) against the repo `.venv`, so a green local
   push implies a green CI run. Any failing lane aborts the push.

2. **Push-target guard.** Blocks pushing dev/non-release refs to the **public**
   release repo (`sddcinfo/autosre.git`). Dev work belongs on **private**
   (`sddcinfo/autosre-private.git`); the public repo is release-only (main +
   release/\*).

Trigger for the guard: a checkout has both remotes configured and someone runs
`git push <public-remote> dev` (or any non-release ref). On 2026-05-22 dev
recipes were accidentally pushed to public this way; this hook prevents
recurrence.

Bypass either check for an intentional push: `git push --no-verify <remote> <refs>`.
