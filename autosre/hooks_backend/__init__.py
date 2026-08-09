"""Recipe-file protection used by the perf harness, pre-commit hook, and CI gate.

The Claude Code Bash/Stop hooks that previously also lived here moved to
the bradlay/claude-code-recipes marketplace plugins (bash-guard,
stop-session-check). What remains is the recipe-content-hash + perf-value
diffing used by ``autosre perf run``, the pre-commit recipe-edit gate,
and the GitHub Actions recipe-CI check.
"""
