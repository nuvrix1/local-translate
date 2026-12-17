"""Streaming adapter; final validation and cache rules remain in translate.py."""

import http.client
import json
from concurrent.futures import ThreadPoolExecutor
import socket
import threading
import time

from sentence_alignment import aligned_parts, alignment_entry

from translate import (TranslationClient, TranslationError, STRICT_GLOSSARY_POLICY,
                       ParagraphWork, MermaidText, applicable_terms, canonical,
                       inline_fallback_eligible, make_prompt,
                       unit_identity, unit_context, unit_prefix,
                       unit_protect, finish_unit)


PREVIEW_INTERVAL = 0.025


class Cancelled(TranslationError):
    pass


class IncompleteModelStreamError(TranslationError):
    pass


def provisional_restore(raw, protected):
    """Restore completed markers; hold a marker back until it is complete."""
    parts, cursor = [], 0
    while (position := raw.find("__K_", cursor)) >= 0:
        parts.append(raw[cursor:position])
        marker = next((tag for tag in protected.mapping if raw.startswith(tag, position)), None)
        if marker is None:
            return "".join(parts)
        parts.append(protected.mapping[marker])
        cursor = position + len(marker)
    tail = raw[cursor:]
    # Only inspect raw prose, never the restored protected original.
    for length in (3, 2, 1):
        if tail.endswith("__K_"[:length]):
            tail = tail[:-length]
            break
    return "".join(parts) + tail


class StreamingClient(TranslationClient):
    def __init__(self, *args, **kwargs):
        self.connection = None
        self.last_connection_use = 0
        self.emit = None
        self.flush_preview = None
        self.cancellation = None
        self.prefix, self.leading = "", ""
        self.protected = None
        self._hold_preview = False
        self._fallback_leaf = False
        self._mermaid_unit = False
        self.last_snapshot = None
        self.last_emit = 0
        self.response = None
        self._lane_lock = threading.Lock()
        self._active_lanes = set()
        self._source_bounds = None
        self.alignment = []
        if kwargs.get("cache"):
            raise TranslationError("The streaming client disables disk caching.")
        kwargs.setdefault("repair_format", True)
        super().__init__(*args, **kwargs)
        self.base_identity = dict(self.identity)
        self.initial_stats = dict(self.stats)

    def check_cancelled(self):
        if self.cancellation is not None and self.cancellation.is_set():
            raise Cancelled("Translation cancelled.")

    def snapshot(self, text, force=False):
        self.check_cancelled()
        if self._mermaid_unit:
            return  # Only final, escaped diagram labels enter document snapshots.
        now = time.perf_counter()
        if text != self.last_snapshot and (force or now - self.last_emit >= PREVIEW_INTERVAL):
            self.emit("snapshot", {"text": text})
            self.last_snapshot, self.last_emit = text, now

    def http(self, endpoint, body=None):
        self.check_cancelled()
        if self.connection is not None and time.monotonic() - self.last_connection_use >= 1:
            self.connection.close()
            self.connection = None
        streaming = endpoint == "/completion" and self.emit is not None
        if streaming:
            body = body | {"stream": True, "cache_prompt": False}
            self.snapshot(self.prefix + self.leading, force=True)
        payload = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        try:
            for attempt in range(2):
                if self.connection is None:
                    self.connection = http.client.HTTPConnection("127.0.0.1", self.model_port,
                                                                 timeout=self.timeout)
                try:
                    self.connection.request("GET" if body is None else "POST", endpoint, payload,
                                            {"Content-Type": "application/json"})
                    self.check_cancelled()
                    response = self.connection.getresponse()
                    self.response = response
                    break
                except (BrokenPipeError, ConnectionResetError, http.client.RemoteDisconnected):
                    self.connection.close()
                    self.connection = None
                    # The native keep-alive may close while the website sits idle.
                    # Retry metadata only, before receiving a response; never
                    # repeat an ambiguously submitted completion request.
                    if attempt or endpoint not in ("/props", "/v1/models", "/apply-template", "/tokenize"):
                        raise
            if response.status != 200:
                raise TranslationError(f"Local server {endpoint} returned HTTP {response.status}.")
            if not streaming:
                return json.loads(response.read())
            chunks, final = [], None
            while True:
                self.check_cancelled()
                line = response.readline()
                if not line:
                    break
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    raise TranslationError("Local model generation failed.")
                delta = chunk.get("content", "")
                if not isinstance(delta, str):
                    raise TranslationError("Local model returned an invalid stream chunk.")
                chunks.append(delta)
                if not self._hold_preview:
                    current = provisional_restore("".join(chunks), self.protected)
                    self.snapshot(self.prefix + self.leading + current.lstrip())
                if chunk.get("stop") is True:
                    final = chunk
                    # Native llama.cpp sends an empty final content field.
                    response.read()
                    break
            if final is None:
                raise IncompleteModelStreamError("Model stream ended without a final result; no translation was cached.")
            return final | {"content": "".join(chunks)}
        except (OSError, http.client.HTTPException, ValueError, TranslationError) as exc:
            if self.connection is not None:
                self.connection.close()
            self.connection = None
            if isinstance(exc, TranslationError):
                raise
            raise TranslationError(f"Local server request {endpoint} failed: {exc}") from exc
        finally:
            if self.response is not None:
                self.response.close()
            self.response = None
            self.last_connection_use = time.monotonic()

    def interrupt(self):
        """Unblock every active stream without stopping an external backend."""
        with self._lane_lock:
            streams = [self, *self._active_lanes]
        for stream in streams:
            sockets = [getattr(stream.connection, "sock", None)]
            # HTTPConnection drops its socket reference on Connection: close;
            # the still-blocked response retains the actual reader socket.
            reader = getattr(stream.response, "fp", None)
            sockets.append(getattr(getattr(reader, "raw", None), "_sock", None))
            for native_socket in sockets:
                if native_socket is not None:
                    try:
                        native_socket.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

    def _generate_once(self, work, prompt, sampling, cancellation=None):
        if self.flush_preview is not None:
            # Deliver any fast cached units before waiting for fresh inference.
            self.flush_preview()
        self.protected = work.protected
        # Whole-unit markup attempts can lose a delimiter before EOS reveals
        # the failure. Hold those previews until validated or host reassembly.
        self._hold_preview = ((bool(work.protected.mapping) or work.code_held) if self._fallback_leaf
                              else (inline_fallback_eligible(work.protected)
                                    or inline_fallback_eligible(work.protected, hold_code=True)))
        if work.completion_requests:
            self.snapshot(self.prefix + self.leading, force=True)
        return super()._generate_once(work, prompt, sampling, cancellation or self.cancellation)

    def _generate_subunit(self, parent_work, leaf_work, raw_prefix, sampling, cancellation=None):
        saved = self.protected, self.prefix, self.leading, self._hold_preview, self._fallback_leaf
        parent, prefix, leading, _, _ = saved
        self.protected = leaf_work.protected
        self.prefix = prefix + leading + provisional_restore(raw_prefix, parent_work.protected)
        self.leading, self._fallback_leaf = "", True
        self.snapshot(self.prefix, force=True)
        try:
            raw = super()._generate_subunit(parent_work, leaf_work, raw_prefix, sampling,
                                           cancellation or self.cancellation)
            self.snapshot(self.prefix + leaf_work.protected.restore(raw).strip(), force=True)
            return raw
        finally:
            self.protected, self.prefix, self.leading, self._hold_preview, self._fallback_leaf = saved

    def paragraph(self, text, *args):
        block_prefix, visible = unit_prefix(text, text.strip())
        self.protected = unit_protect(text, visible)
        self.leading = (getattr(text, "target_separator", "")
                        + text[:len(text) - len(text.lstrip())] + block_prefix)
        self._mermaid_unit = isinstance(text, MermaidText)
        try:
            return super().paragraph(text, *args)
        finally:
            self._mermaid_unit = False

    def stream_translate(self, body, emit, cancellation, *, flush_preview=None):
        self._check_owner()
        self.emit, self.cancellation = emit, cancellation
        self.flush_preview = flush_preview
        self.prefix, self.last_snapshot, self.last_emit = "", None, 0
        self.alignment = []
        self._source_bounds = (0, len(body["text"]))
        self.strict_glossary = body["strict_glossary"]
        self.identity = dict(self.base_identity)
        if self.strict_glossary:
            self.identity["strict_glossary_policy"] = {"strict": True, **STRICT_GLOSSARY_POLICY}
        self.stats = {key: value if key in ("workers", "startup_ms")
                      else 0 for key, value in self.initial_stats.items()}
        try:
            # Run shared validation before emitting provisional output.
            super().translate("", body["source"], body["target"], body["glossary"])
            units = list(aligned_parts(body["text"], body.get("match_sentences", False), body["target"]))
            if self.workers > 1:
                return self._stream_parallel(dict(body) | {"glossary": dict(body["glossary"])}, units)
            cursor = 0
            for translate, part, kind in units:
                self._source_bounds = (cursor, cursor + len(part))
                cursor += len(part)
                self.check_cancelled()
                target_start = len(self.prefix)
                self.prefix += (self.paragraph(part, body["source"], body["target"],
                                               body["glossary"], "") if translate else part)
                if kind is not None:
                    self.alignment.append(alignment_entry(*self._source_bounds,
                        target_start, len(self.prefix), kind))
                self.snapshot(self.prefix, force=True)
            return self.prefix
        except TranslationError as exc:
            if not hasattr(exc, "source_start"):
                self._mark_failure(exc, self._source_bounds)
            raise
        finally:
            self.emit = self.cancellation = self.flush_preview = None

    @staticmethod
    def _mark_failure(exc, bounds):
        exc.source_start, exc.source_end = bounds

    def _stream_parallel(self, body, units):
        # Cache/planning/final assembly stay on this client's owner thread.
        # The workers share verified configuration, never mutable transports.
        parts, groups, source_bounds, descriptors = [], {}, {}, []
        cursor = 0
        runtime, sampling = json.loads(canonical(self.identity)), dict(self.sampling)
        for translate, text, kind in units:
            self._source_bounds = (cursor, cursor + len(text))
            cursor += len(text)
            descriptors.append((*self._source_bounds, kind))
            if not translate or not text.strip():
                parts.append(text)
                continue
            self.stats["paragraphs"] += 1
            stripped = text.strip()
            block_prefix, visible = unit_prefix(text, stripped)
            protected = unit_protect(text, visible)
            if protected.contains_only_protected():
                self.stats["protected_only"] += 1
                parts.append(text)
                continue
            leading = text[:len(text) - len(text.lstrip())] + block_prefix
            trailing = text[len(text.rstrip()):]
            prompt = make_prompt(protected, body["source"], body["target"], body["glossary"], unit_context(text))
            required = (applicable_terms(protected, body["glossary"], body["source"], body["target"])
                        if self.strict_glossary else ())
            identity = unit_identity(runtime, prompt, stripped, body["source"], body["target"],
                                     protected.table_cell)
            if identity in groups:
                self.stats["coalesced_paragraphs"] += 1
            else:
                groups[identity] = ParagraphWork(protected, prompt, identity,
                    required_terms=required, target_language=body["target"],
                    source_language=body["source"], glossary=dict(body["glossary"]),
                    context=unit_context(text), mermaid_label=isinstance(text, MermaidText))
                source_bounds[identity] = self._source_bounds
            parts.append((identity, protected, leading, trailing, text))
        previews, results = {}, {}
        next_part = 0

        def display(force=False):
            # Freeze each completed part in source order. Only the first
            # unfinished part may contribute a provisional suffix.
            nonlocal next_part
            start = next_part
            suffix = ""
            while next_part < len(parts):
                part = parts[next_part]
                if not isinstance(part, str):
                    identity, protected, leading, trailing, source = part
                    if identity not in results:
                        suffix = getattr(source, "target_separator", "") + leading + previews.get(identity, "").lstrip()
                        break
                    restored = protected.restore(results[identity]).strip()
                    parts[next_part] = finish_unit(source, leading + restored + trailing)
                next_part += 1
            if next_part > start:
                self.prefix += "".join(parts[start:next_part])
            self.snapshot(self.prefix + suffix, force=force)

        display(force=True)
        if not groups:
            return self._aligned_output(parts, descriptors)
        batch_cancelled = threading.Event()
        cancellation = _CombinedCancellation(self.cancellation, batch_cancelled)
        condition = threading.Condition()
        updates = {}

        def publish(identity, event, data):
            if cancellation.is_set():
                raise Cancelled("Translation cancelled.")
            with condition:
                # Keep one unread snapshot per lane, merging producer updates
                # when the browser/owner is slower than native token delivery.
                updates[identity] = data
                condition.notify()

        def generate(work):
            lane = _StreamLane(self, work, lambda event, data: publish(work.identity, event, data),
                               cancellation)
            with self._lane_lock:
                self._active_lanes.add(lane)
            try:
                raw = lane._generate(work, sampling, cancellation)
                return raw
            finally:
                lane.close()
                with self._lane_lock:
                    self._active_lanes.discard(lane)
                with condition:
                    condition.notify()

        pending, futures = iter(groups.items()), {}
        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="web-paragraph") as executor:
            def admit():
                while len(futures) < self.workers:
                    item = next(pending, None)
                    if item is None:
                        return
                    identity, work = item
                    futures[executor.submit(generate, work)] = identity
                    self.stats["max_inflight"] = max(self.stats["max_inflight"], len(futures))

            try:
                admit()
                while futures:
                    self.check_cancelled()
                    with condition:
                        ready_updates = dict(updates)
                        updates.clear()
                    previews.update({identity: data["text"] for identity, data in ready_updates.items()})
                    for future in [item for item in futures if item.done()]:
                        identity = futures.pop(future)
                        try:
                            results[identity] = future.result()
                        except TranslationError as exc:
                            self._mark_failure(exc, source_bounds[identity])
                            raise
                    display()
                    admit()
                    if futures:
                        with condition:
                            if not updates and not any(item.done() for item in futures):
                                condition.wait(timeout=PREVIEW_INTERVAL)
                self.check_cancelled()
            except BaseException:
                batch_cancelled.set()
                self.interrupt()
                for future in futures:
                    future.cancel()
                raise
            finally:
                executor.shutdown(wait=True, cancel_futures=batch_cancelled.is_set())
                for work in groups.values():
                    self._record_work(work)
        self.check_cancelled()
        self.prefix = self._aligned_output(parts, descriptors)
        self.snapshot(self.prefix, force=True)
        return self.prefix

    def _aligned_output(self, parts, descriptors):
        target_cursor = 0
        for rendered, (source_start, source_end, kind) in zip(parts, descriptors):
            target_end = target_cursor + len(rendered)
            if kind is not None:
                self.alignment.append(alignment_entry(source_start, source_end,
                    target_cursor, target_end, kind))
            target_cursor = target_end
        return "".join(parts)

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        super().close()


class _CombinedCancellation:
    def __init__(self, document, batch):
        self.document, self.batch = document, batch

    def is_set(self):
        return self.document.is_set() or self.batch.is_set()


class _StreamLane(StreamingClient):
    """HTTP-only worker initialized from the already verified owner client."""
    def __init__(self, owner, work, emit, cancellation):
        self.cache = None
        self.model_port, self.timeout = owner.model_port, owner.timeout
        self.context, self.generation_tokens = owner.context, owner.generation_tokens
        self.repair_format = owner.repair_format
        self.strict_glossary = owner.strict_glossary
        self.connection = self.response = None
        self.last_connection_use = self.last_emit = 0
        self.emit, self.cancellation = emit, cancellation
        self.flush_preview = None
        self.prefix = self.leading = ""
        self.protected, self.last_snapshot = work.protected, None
        self._hold_preview = self._fallback_leaf = False
        self._mermaid_unit = work.mermaid_label

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
