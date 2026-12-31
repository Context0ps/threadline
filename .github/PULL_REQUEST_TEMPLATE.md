## Summary

<!-- What does this PR change, and why? -->

## Type of change

- [ ] Docs / license / packaging
- [ ] Tests or CI
- [ ] Bug fix (behavior-preserving)
- [ ] Feature behind a Threadline-named opt-in flag
- [ ] Other (explain)

## Checklist

- [ ] `python -m unittest discover -s tests -p 'test_*.py'` passes
- [ ] `python -m py_compile src/threadline/*.py` passes
- [ ] Commits are DCO signed (`git commit -s`)
- [ ] No datasets, `.env` files, or secrets are included
- [ ] Behavior changes use a Threadline-named opt-in flag and are recorded in `docs/evaluation-protocol.md`
- [ ] Library / MCP / CLI defaults and registered prompt hashes are unchanged unless this PR explicitly documents otherwise

## Test plan

<!-- Commands you ran and what you checked. -->
