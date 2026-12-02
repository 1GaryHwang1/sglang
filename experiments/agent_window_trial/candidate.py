from sglang.srt.managers.schedule_policy import match_prefix_for_req


def rank(waiting_queue, engine_view):
    if len(waiting_queue) < 2:
        return

    waiting_queue.sort(key=lambda req: req.time_stats.wait_queue_entry_time)
    newest_entry = waiting_queue[-1].time_stats.wait_queue_entry_time

    def priority(req):
        entered = req.time_stats.wait_queue_entry_time
        if newest_entry - entered >= 1.5:
            return (0, entered, 0)

        match_prefix_for_req(engine_view.tree_cache, req, include_req=True)
        remaining = max(1, len(req.origin_input_ids) - req.num_matched_prefix_tokens)
        return (1, remaining, entered)

    head = waiting_queue[:32]
    head.sort(key=priority)
    waiting_queue[:len(head)] = head
