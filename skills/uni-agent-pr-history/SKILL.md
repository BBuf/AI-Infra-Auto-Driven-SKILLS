---
name: uni-agent-pr-history
description: Use when planning or reviewing a verl-project/uni-agent change that needs historical PR evidence for Gateway trajectories, sandbox lifecycle, routing, agent integration, tools, or framework ownership.
---

# uni-agent PR history

Start with the uni-agent path, failing test, or PR number from the change under review. The [contributor library](https://github.com/verl-project/uni-agent/tree/f93f592286199b0a42a7d0848bf7a4c620881321/skills/uni-agent-knowledge) is maintained separately from this collection. These links pin the English edition proposed in [uni-agent #366](https://github.com/verl-project/uni-agent/pull/366); they do not require the library to be present on the default branch.

1. Open the matching [subsystem report](https://github.com/verl-project/uni-agent/tree/f93f592286199b0a42a7d0848bf7a4c620881321/skills/uni-agent-knowledge/references/atlas). Search its timeline for the exact source path, test, or PR number.
2. Follow the primary decision card to the original review and the landed diff. A later caller shows reuse; a path match shows only that a file changed. Keep closed proposals and open watch entries separate from merged behavior.
3. Confirm the cited symbol and test in the checkout under review. Report the owning layer, the PR and reason, the constraint that still holds, and the smallest relevant validation. If the history only identifies a path, say so.

For example, [#335](https://github.com/verl-project/uni-agent/pull/335) changed a router restart test. The [routing report](https://github.com/verl-project/uni-agent/blob/f93f592286199b0a42a7d0848bf7a4c620881321/skills/uni-agent-knowledge/references/atlas/routing/README.md#pr-302) traces it to [#302](https://github.com/verl-project/uni-agent/pull/302): a replacement publisher can restart at the same address with sequence numbers reset to zero. Switching the test to a new address or transport could hide a stale replay cursor. The later fix changed teardown while preserving that scenario.

For offline lookup, use a uni-agent checkout containing the library. If your checkout lacks it, fetch #366 into a separate worktree, without changing the branch you are reviewing:

```bash
git fetch https://github.com/verl-project/uni-agent.git refs/pull/366/head
git worktree add --detach ../uni-agent-history f93f592286199b0a42a7d0848bf7a4c620881321
cd ../uni-agent-history
```

Run the following from that worktree (or any checkout containing the library). Only the Python standard library is needed. The query belongs to uni-agent, not to the BBuf plugin.

```bash
python3 skills/uni-agent-knowledge/scripts/query.py --pr 335 --limit 1
python3 skills/uni-agent-knowledge/scripts/query.py --module routing --source-path tests/uni_agent/agent_aware_router/collectors/test_zmq_transport.py
```
