# SPDX-License-Identifier: Apache-2.0
"""Request-local external point-mass proposals for fixed vLLM 0.32 V2 MTP.

No clock, output path, global suffix corpus or target sampling change.
Every original MTP forward and cache update remains in place.
"""
from __future__ import annotations

from collections import Counter
from threading import RLock
import weakref

import torch

FIELDS = ("response_preparation_version", "response_preparation_tokens",
          "response_preparation_target_key")
MAX_TOKENS = 64


def parse_proposal(extra_args, expected_key: str, vocabulary_size: int) -> list[int]:
    if not isinstance(extra_args, dict):
        return []
    if type(extra_args.get(FIELDS[0])) is not int or extra_args[FIELDS[0]] != 1:
        return []
    if extra_args.get(FIELDS[2]) != expected_key:
        return []
    values = extra_args.get(FIELDS[1])
    if not isinstance(values, list) or not 1 <= len(values) <= MAX_TOKENS:
        return []
    if any(type(t) is not int or not 0 <= t < vocabulary_size for t in values):
        return []
    return values.copy()


class ResponsePreparation:
    def __init__(self, max_requests: int, steps: int, vocabulary_size: int,
                 expected_key: str, device: torch.device, *, evidence: bool = False):
        self.expected_key = expected_key
        self.vocabulary_size = vocabulary_size
        self.steps = steps
        self.sources = ProposalSources(max_requests, steps, device) if evidence else None
        self.tokens = torch.full((max_requests, MAX_TOKENS), -1, dtype=torch.int64, device=device)
        self.lengths = torch.zeros(max_requests, dtype=torch.int64, device=device)
        self.blocks = torch.full((max_requests, steps), -1, dtype=torch.int64, device=device)
        self.prefix_positions = torch.arange(MAX_TOKENS, device=device, dtype=torch.int64)
        self.step_positions = torch.arange(steps, device=device, dtype=torch.int64)

    def clear(self, slot: int) -> None:
        if self.sources is not None:
            self.sources.clear(slot)
        self.lengths[slot] = 0
        self.tokens[slot].fill_(-1)
        self.blocks[slot].fill_(-1)

    def add(self, slot: int, extra_args) -> None:
        self.clear(slot)  # Slot reuse / no-candidate additions cannot inherit a prior request.
        values = parse_proposal(extra_args, self.expected_key, self.vocabulary_size)
        if values:
            self.tokens[slot, :len(values)] = torch.tensor(values, dtype=torch.int64, device=self.tokens.device)
            self.lengths[slot] = len(values)

    def reset_blocks(self) -> None:
        """Dummy/profile runs never consume a live request's candidate block."""
        self.blocks.fill_(-1)
        if self.sources is not None:
            self.sources.selected.fill_(-1)

    def prepare(self, all_token_ids: torch.Tensor, total_len: torch.Tensor,
                prompt_len: torch.Tensor, idx_mapping: torch.Tensor,
                num_sampled: torch.Tensor) -> None:
        """Called after actual sampled-token postprocessing, outside draft graphs.

        Only exact accepted-output prefixes are reused. A mismatch remains a mismatch
        for the rest of this output, so a proposal cannot restart or double-count.
        A whole block is either external or original MTP; a short remainder uses MTP.
        """
        slots = idx_mapping.to(torch.int64)
        if self.sources is not None:
            self.sources.selected.index_fill_(0, slots, -1)
        starts = prompt_len[slots].to(torch.int64)
        output_lengths = total_len[slots].to(torch.int64) - starts
        proposals = self.tokens[slots]
        positions = starts[:, None] + self.prefix_positions[None, :]
        safe_positions = positions.clamp(0, all_token_ids.shape[1] - 1)
        actual = all_token_ids[slots[:, None], safe_positions]
        compared = self.prefix_positions[None, :] < output_lengths[:, None]
        prefix_ok = (~compared | (actual == proposals)).all(dim=1)
        eligible = ((num_sampled > 0) & (output_lengths > 0)
                    & (output_lengths + self.steps <= self.lengths[slots])
                    & (output_lengths + self.steps <= MAX_TOKENS) & prefix_ok)
        indexes = (output_lengths[:, None] + self.step_positions[None, :]).clamp(0, MAX_TOKENS - 1)
        proposed = proposals.gather(1, indexes)
        self.blocks.index_copy_(0, slots, torch.where(eligible[:, None], proposed, -1))

    def choose(self, original: torch.Tensor, idx_mapping: torch.Tensor,
               draft_step: torch.Tensor) -> torch.Tensor:
        # Keep the dynamic scalar step on device during CUDA graph capture/replay.
        # Scalar advanced indexing can otherwise ask CUDA for a host-side index.
        slots = idx_mapping.to(torch.int64)
        # Upstream graph padding uses -1; preserve advanced indexing's last-row lookup.
        slots = torch.where(slots < 0, slots + self.blocks.shape[0], slots)
        flat_index = slots * self.steps + draft_step.to(torch.int64)
        external = self.blocks.reshape(-1).gather(0, flat_index)
        result = torch.where(external >= 0, external, original)
        if self.sources is not None:
            self.sources.select(idx_mapping, draft_step, result, original, external >= 0)
        return result


class ProposalSources:
    """Per-slot provenance from the actual greedy selection. -1 is unknown,
    external ids use 2*t plus a bit for differing from MTP, and native MTP uses -2-t.
    The scratch padding row never aliases a real request during graph replay.
    """
    def __init__(self, slots, steps, device):
        self.selected = torch.full((slots + 1, steps), -1, dtype=torch.int64, device=device)
        self.issued = torch.full((slots, steps), -1, dtype=torch.int64, device=device)
        self.pos = torch.arange(steps, device=device)

    def clear(self, slot):
        self.selected[slot].fill_(-1)
        self.issued[slot].fill_(-1)

    def select(self, idx_mapping, step, result, original, external):
        slots = idx_mapping.to(torch.int64)
        dest = torch.where(slots >= 0, slots, self.issued.shape[0])
        ids = result.to(torch.int64)
        encoded = torch.where(external, 2 * ids + (result != original), -2 - ids)
        # All padding writes target a private row with the same unknown value.
        index = dest * self.issued.shape[1] + step.to(torch.int64)
        self.selected.view(-1).scatter_(0, index, torch.where(slots >= 0, encoded, -1))

    @staticmethod
    def token_ids(codes):
        return torch.where(codes >= 0, codes // 2, -2 - codes)

    def commit(self, idx_mapping, drafts):
        # Only the real proposer writes req_states.draft_tokens. Dummy/profile
        # calls may reuse scratch, but cannot relabel a previous real block.
        slots = idx_mapping.to(torch.int64)
        selected = self.selected[slots]
        ids = self.token_ids(selected)
        self.issued.index_copy_(0, slots, torch.where((drafts >= 0) & (ids == drafts), selected, -1))

    def verification(self, batch, prefill_len):
        # The original gather_draft_sampled indexes input_ids[logits_indices].
        # Local row 0 is the preceding token; rows 1..k are the actual drafts.
        slots = batch.idx_mapping.to(torch.int64)
        cu = batch.cu_num_logits.to(torch.int64)
        local = self.pos + 1
        indices = torch.minimum(cu[:-1, None] + local, cu[1:, None] - 1)
        positions = batch.logits_indices[indices]
        actual = batch.input_ids[positions]
        issued = self.issued[slots]
        ids = self.token_ids(issued)
        known = ((issued != -1) & (ids == actual) & (local < (cu[1:] - cu[:-1])[:, None])
                 & (batch.positions[positions] - local >= prefill_len[slots, None]))
        tags = torch.where(issued >= 0, 1 + (issued & 1), 0).to(torch.int8)
        return torch.where(known, tags, -1)


class PendingVerification:
    """Compose the native AsyncOutput copy and completion callbacks with any
    existing auxiliary connector. No new host synchronization or per-token ids
    on the wire. The GPU tensor is held until the original copy_event settles.
    """
    def __init__(self, prior, output, tags, batch, grammar):
        self.prior = prior
        self.output = output
        self.tags = tags
        self.drafted = tuple(batch.num_draft_tokens_per_req)
        self.limits = {}
        if grammar is not None:
            acceptable = grammar.num_acceptable_drafts
            self.limits = {rid: 0 if acceptable is None else int(acceptable[i])
                           for i, rid in enumerate(grammar.structured_output_request_ids)}

    def enqueue_cpu_copy(self, *, num_sampled, num_rejected):
        if self.prior is not None:
            self.prior.enqueue_cpu_copy(num_sampled=num_sampled, num_rejected=num_rejected)
        self.host_tags = self.tags.to('cpu', non_blocking=True, copy=True)
        self.sampled, self.rejected = num_sampled, num_rejected

    def process_output(self):
        original = self.prior.process_output() if self.prior is not None else None
        try:
            self.output.response_preparation_verification = {
                rid: (row[:int(k)], int(n), int(rej), self.limits.get(rid))
                for rid, row, k, n, rej in zip(self.output.req_ids, self.host_tags.tolist(), self.drafted,
                                               self.sampled, self.rejected, strict=True) if k
            }
        except (TypeError, ValueError, IndexError):
            self.output.response_preparation_verification = None
        return original


class RequestVerification:
    """Scheduler-local accounting for settled standard, one-bonus verification;
    original sampled tokens and scheduler results are never modified.
    """
    def __init__(self):
        self.blocks = []
        self.seen = False
        self.uncertain = False
        self.first_difference = None
        self.pending = {}
        self.missing_return = False
        self.on_missing_return = None
        self.terminal_lock = None
        self.terminal = None
        self.inflight_at_stop = None
        self.missing_zero_draft = 0
        self.conflicting_zero_draft = 0
        self.discarded = {"batches": 0, "scheduled_tokens": 0, "draft_tokens": 0, "sampled_tokens": 0}

    def issued(self, batch, tokens):
        # SchedulerOutput remains owned by the native queue. Keep its identity, not its payload.
        key = id(batch)
        if key in self.pending:
            self.uncertain = True
            return
        owner = weakref.ref(self)

        def lost(ref):
            evidence = owner()
            if evidence is not None:
                entry = evidence.pending.get(key)
                if entry is not None and entry[0] is ref:
                    evidence.uncertain = evidence.missing_return = True
                    evidence.pending.pop(key, None)
                    evidence.abandon()

        self.pending[key] = (weakref.ref(batch, lost), tokens)

    def returned(self, batch, tokens):
        entry = self.pending.get(id(batch))
        if entry is None or entry[0]() is not batch:
            self.uncertain = True
            return False
        del self.pending[id(batch)]
        if entry[1] != tokens:
            self.uncertain = True
            return False
        return True

    def stop(self, rid, reason, inflight, identity):
        self.inflight_at_stop = inflight
        issued_steps = tuple(self.pending.values())
        issued = sum(tokens for _, tokens in issued_steps)
        if issued != inflight or any(ref() is None for ref, _ in issued_steps):
            self.uncertain = True
        if (inflight > 0 and self.seen and self.blocks and not self.uncertain
                and reason in ("STOP", "LENGTH") and isinstance(identity, tuple)
                and len(identity) == 2 and identity[0] == rid and isinstance(identity[1], str) and identity[1]):
            self.terminal_lock = RLock()
            self.terminal = (rid, reason, identity)
            return None
        self.pending.clear()
        return self.finish(rid, reason, inflight, identity)

    def defer(self, draining, emit):
        rid, _, _ = self.terminal
        draining[rid] = self

        def release_unknown():
            with self.terminal_lock:
                if self.terminal is None or draining.get(rid) is not self:
                    return
                del draining[rid]
                owner, reason, identity = self.terminal
                self.terminal = self.on_missing_return = None
                self.pending.clear()
                row = self.finish(owner, reason, self.inflight_at_stop, identity)
                self.blocks.clear()
                self.first_difference = None
            emit(row)

        self.on_missing_return = release_unknown
        # A batch could have expired between the stop decision and registration.
        if self.missing_return:
            release_unknown()

    def abandon(self):
        self.uncertain = self.missing_return = True
        notify = self.on_missing_return
        if notify is not None:
            notify()

    @staticmethod
    def _discarded_row(batch, output, rid, bonus):
        # An already-closed request takes the original scheduler early-continue.
        # Treat absent/sentinel worker rows as unknown for this request only.
        indexes = getattr(output, "req_id_to_index", None)
        ids = getattr(output, "req_ids", None)
        rows = getattr(output, "sampled_token_ids", None)
        drafts = getattr(batch, "scheduled_spec_decode_tokens", None)
        if not (isinstance(indexes, dict) and isinstance(ids, list)
                and isinstance(rows, list) and isinstance(drafts, dict)):
            return None
        index = indexes.get(rid)
        if not (type(index) is int and 0 <= index < min(len(ids), len(rows))
                and ids[index] == rid and ids.count(rid) == 1):
            return None
        tokens, proposed = rows[index], drafts.get(rid, [])
        if not (isinstance(tokens, list) and all(type(t) is int and t >= 0 for t in tokens)
                and isinstance(proposed, list)):
            return None
        drafted, sampled = len(proposed), len(tokens)
        swept = RequestVerification()
        swept.observe(getattr(output, "response_preparation_verification", None), rid,
                      drafted, sampled, bonus, False)
        return (drafted, sampled) if swept.seen and not swept.uncertain else None

    def discard_return(self, batch, output, rid, tokens, bonus, discarded):
        # The native early-continue must rule out delivery of this exact already-issued batch.
        if self.terminal_lock is None:
            self.uncertain = True
            return None
        with self.terminal_lock:
            if self.terminal is None or self.terminal[0] != rid:
                self.uncertain = True
                return None
            if self.returned(batch, tokens):
                actual = self._discarded_row(batch, output, rid, bonus) if discarded else None
                if actual is None:
                    self.uncertain = True
                else:
                    drafted, sampled = actual
                    self.discarded["batches"] += 1
                    self.discarded["scheduled_tokens"] += tokens
                    self.discarded["draft_tokens"] += drafted
                    self.discarded["sampled_tokens"] += sampled
            terminal = self.terminal
            if self.pending or terminal is None:
                return None
            self.terminal = self.on_missing_return = None
            owner, reason, identity = terminal
            return self.finish(owner, reason, 0, identity)

    def observe(self, rows, rid, drafted, sampled, bonus, stale):
        if not isinstance(rows, dict) or stale:
            self.uncertain = True
        else:
            self.seen = True
        if drafted == 0:
            if not isinstance(rows, dict):
                self.missing_zero_draft += 1
            elif rid in rows:
                self.conflicting_zero_draft += 1
                self.uncertain = True
            return
        row = rows.get(rid) if isinstance(rows, dict) else None
        if isinstance(row, (list, tuple)) and len(row) == 4 and sampled > 0 and bonus == 1 and not stale:
            tags, n, rejected, grammar = row
            accepted = sampled - 1
            if (isinstance(tags, (list, tuple)) and len(tags) == drafted
                    and type(n) is int and n == sampled and type(rejected) is int and rejected == drafted - accepted
                    and 0 <= accepted <= drafted and (grammar is None or type(grammar) is int and grammar >= accepted)
                    and all(type(tag) is int for tag in tags)
                    and (all(tag == 0 for tag in tags) or all(tag in (1, 2) for tag in tags))):
                changed = tags.count(2)
                if changed and self.first_difference is None:
                    index = tags.index(2)
                    self.first_difference = {'block': len(self.blocks), 'draft_index': index, 'accepted': index < accepted}
                self.blocks.append((('external' if tags[0] else 'mtp'), drafted, accepted,
                                    None if grammar is None else min(grammar, drafted),
                                    changed, tags[:accepted].count(2)))
                return
        self.blocks.append(('unknown', drafted, None, None, None, None))
        self.uncertain = True

    def finish(self, rid, reason, inflight, identity=None):
        complete = self.seen and not self.uncertain and inflight == 0 and reason in ('STOP', 'LENGTH')
        first_rejection = first_mtp = first_mtp_after_external = None
        external_seen = False
        totals = {k: {'drafted': 0, 'accepted': 0} for k in ('external', 'mtp')}
        different = {'drafted': 0, 'accepted': 0}
        for index, (source, drafted, accepted, limit, changed, accepted_changes) in enumerate(self.blocks):
            if source == 'unknown':
                continue
            totals[source]['drafted'] += drafted
            totals[source]['accepted'] += accepted
            if source == 'external':
                external_seen = True
                different['drafted'] += changed
                different['accepted'] += accepted_changes
                if accepted < drafted and first_rejection is None:
                    first_rejection = {'block': index, 'draft_index': accepted,
                                       'cause': 'grammar_limit' if limit is not None and accepted >= limit else 'target'}
            else:
                if first_mtp is None:
                    first_mtp = index
                if external_seen and first_mtp_after_external is None:
                    first_mtp_after_external = index
        external_id = None
        if (isinstance(identity, tuple) and len(identity) == 2 and identity[0] == rid
                and isinstance(identity[1], str) and identity[1]):
            external_id = identity[1]
        return {'request_id': rid, 'external_request_id': external_id,
                'terminal': reason, 'status': 'complete' if complete else 'unknown',
                'counts': totals if complete else None, 'external_different_from_mtp': different if complete else None,
                'first_external_difference_from_mtp': self.first_difference if complete else None,
                'first_external_rejection': first_rejection if complete else None,
                'first_mtp_block': first_mtp if complete else None,
                'first_mtp_after_external_block': first_mtp_after_external if complete else None,
                'settlement': {'seen': int(self.seen), 'uncertain': int(self.uncertain),
                               'missing_return': int(self.missing_return),
                               'inflight_at_stop': inflight if self.inflight_at_stop is None else self.inflight_at_stop,
                               'missing_zero_draft': self.missing_zero_draft,
                               'conflicting_zero_draft': self.conflicting_zero_draft},
                'discarded_after_terminal': self.discarded.copy() if complete else None,
                'blocks': [{'source': source, 'drafted': drafted, 'accepted_prefix': accepted, 'grammar_limit': limit,
                            'different_from_mtp': changed, 'accepted_different_from_mtp': accepted_changes}
                           for source, drafted, accepted, limit, changed, accepted_changes in self.blocks]}


def _numeric_verification(row):
    """Read only the attested numeric fields. Never export private IDs or raw rows."""
    def count(value):
        if type(value) is not int or value < 0:
            raise ValueError("invalid count")
        return value

    def pair(values):
        drafted, accepted = count(values['drafted']), count(values['accepted'])
        if accepted > drafted:
            raise ValueError("invalid prefix")
        return {'drafted': drafted, 'accepted': accepted}

    try:
        if row['status'] != 'complete':
            return None
        result = {'counts': {source: pair(row['counts'][source]) for source in ('external', 'mtp')},
                  'external_different_from_mtp': pair(row['external_different_from_mtp'])}
        for key in ('first_mtp_block', 'first_mtp_after_external_block'):
            result[key] = None if row[key] is None else count(row[key])
        for key in ('first_external_difference_from_mtp', 'first_external_rejection'):
            entry = row[key]
            if entry is None:
                result[key] = None
                continue
            position = {'block': count(entry['block']), 'draft_index': count(entry['draft_index'])}
            if key == 'first_external_rejection':
                if entry['cause'] not in ('target', 'grammar_limit'):
                    return None
                position['grammar_limit'] = int(entry['cause'] == 'grammar_limit')
            else:
                if type(entry['accepted']) is not bool:
                    return None
                position['accepted'] = int(entry['accepted'])
            result[key] = position
        return result
    except (KeyError, TypeError, ValueError):
        return None


def counts_for_admissions(response_ids, receipts):
    """Match witnessed SSE IDs to one-to-one private terminal rows in a sealed RAM window.
    Return only numeric measurements (or None) in the supplied admission order.
    No string transformation, ordering assumption or data from an unjoined request.
    """
    expected, rows = list(response_ids), list(receipts)
    ids = ('request_id', 'external_request_id')
    if any(not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k] for k in ids)
           for row in rows):
        # An unbound terminal in this window has no provable external owner.
        return [None] * len(expected)
    admissions = Counter(s for s in expected if isinstance(s, str) and s)
    internal = Counter(row['request_id'] for row in rows)
    external = Counter(row['external_request_id'] for row in rows)
    joined = {row['external_request_id']: row for row in rows
              if internal[row['request_id']] == external[row['external_request_id']] == 1}
    return [_numeric_verification(joined[s]) if isinstance(s, str) and s in joined and admissions[s] == 1 else None
            for s in expected]
