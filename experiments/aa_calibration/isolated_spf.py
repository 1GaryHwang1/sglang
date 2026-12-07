"""Stage the dense-KV part of upstream c7e8a6ea18 outside the source tree.

The local prefill budget predates the upstream unfinished_input_len argument.
For the Qwen full-attention pool, both are exactly the same total-offset charge.
"""

import difflib
from pathlib import Path


def stage(root, repo):
    source = repo / "python/sglang/srt/managers/schedule_policy.py"
    original = source.read_text()
    marker = "        # Return if chunked prefill not finished\n"
    assert original.count(marker) == 1
    charge = """        # Upstream #50955: protect the rest of a capped continuation from
        # requests admitted later in the same prefill pass (dense KV only).
        if truncated and self.chunked_req_limit is not None:
            from sglang.srt.mem_cache.prefill_budget import PrefillBudget
            assert type(self.memory_budget) is PrefillBudget
            self.memory_budget.total_offset += (
                self.ceil_paged_tokens(cand_extend_input_len - new_len)
                + min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
            )

"""
    modified = (
        original
        if "cand_extend_input_len - new_len" in original
        else original.replace(marker, charge + marker)
    )
    compile(modified, str(source), "exec")
    dest = root / "isolated-spf"
    dest.mkdir(exist_ok=True)
    target = dest / source.name
    target.write_text(modified)
    (dest / "backport.diff").write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                modified.splitlines(keepends=True),
                fromfile="original/schedule_policy.py",
                tofile="isolated/schedule_policy.py",
            )
        )
    )
    return target
