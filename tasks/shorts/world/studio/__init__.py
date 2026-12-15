"""Shorts studio: the fixed, tested code behind every episode.

Episodes contain only content (script, sources, ``plan.yaml``); everything
deterministic or paid lives in this package and is driven through the ``studio``
CLI (``studio.cli``). Start reading at:

- ``studio.plan``: the schema of an episode's single planning file
- ``studio.clock``: turns the plan plus measured voice timings into frame numbers
- ``studio.gateway``: the only path to a model API (dry run, cache, budget, ledger)
"""
