#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
"""Document-level metadata from per-chunk LLM metadata, shared by the original and the
refactored task executor."""

import json
import logging
import os

from api.db.services.doc_metadata_service import DocMetadataService
from api.db.services.document_service import DocumentService
from common.metadata_utils import count_chunk_metadata, merge_aggregated_metadata, select_metadata_values
from rag.utils.redis_conn import REDIS_CONN, RedisDistributedLock

DOC_METADATA_MIN_RATIO = float(os.environ.get("DOC_METADATA_MIN_RATIO", "0.05"))
DOC_METADATA_DROP_VALUES = tuple(v.strip() for v in os.environ.get("DOC_METADATA_DROP_VALUES", "None,Not Specified,General").split(",") if v.strip())
DOC_METADATA_COUNTS_TTL = 7 * 24 * 3600


def update_doc_metadata_from_chunks(doc_id: str, chunk_metas: list, metadata_conf: list):
    """Fold one sub-task's chunk metadata into the document-level metadata.

    A document is parsed as many page-range sub-tasks, so value frequencies are accumulated
    across them in a Redis hash (keyed by the parse run's ``process_begin_at``) and the
    document metadata is recomputed from the running totals. That way ``DOC_METADATA_MIN_RATIO``
    is applied to the whole document, not to each 12-page slice. Falls back to a plain
    per-sub-task union if Redis is unavailable.
    """
    total, counts, others = count_chunk_metadata(chunk_metas, metadata_conf, DOC_METADATA_DROP_VALUES)
    if not total:
        return None
    schema_keys = {c.get("key") for c in metadata_conf if isinstance(c, dict)}
    try:
        _, doc = DocumentService.get_by_id(doc_id)
        key = f"doc_meta_counts:{doc_id}:{doc.process_begin_at}"
        pipe = REDIS_CONN.REDIS.pipeline()
        pipe.hincrby(key, "__total__", total)
        for k, vals in counts.items():
            for v, n in vals.items():
                pipe.hincrby(key, json.dumps([k, v], ensure_ascii=False), n)
        pipe.expire(key, DOC_METADATA_COUNTS_TTL)
        pipe.execute()

        lock = RedisDistributedLock(f"{key}:lock", timeout=60, blocking_timeout=60)
        if not lock.acquire():
            raise TimeoutError(f"cannot lock {key}")
        try:
            acc_total, acc_counts = 0, {}
            for field, n in REDIS_CONN.REDIS.hgetall(key).items():
                field = field.decode() if isinstance(field, bytes) else field
                if field == "__total__":
                    acc_total = int(n)
                    continue
                k, v = json.loads(field)
                # different sub-tasks may have seen different spellings of a free-text value
                bucket = acc_counts.setdefault(k, {})
                canon = next((x for x in bucket if x.lower() == v.lower()), v)
                bucket[canon] = bucket.get(canon, 0) + int(n)
            selected = select_metadata_values(acc_total, acc_counts, metadata_conf, min_ratio=DOC_METADATA_MIN_RATIO)
            existing = DocMetadataService.get_document_metadata(doc_id)
            existing = existing if isinstance(existing, dict) else {}
            metadata = {k: v for k, v in existing.items() if k not in schema_keys}
            metadata.update({k: v for k, v in others.items() if k not in metadata})
            metadata.update(selected)
            return DocMetadataService.update_document_metadata(doc_id, metadata)
        finally:
            lock.release()
    except Exception:
        logging.exception("doc metadata: frequency accumulation failed for %s, falling back to per-sub-task union", doc_id)
        new = dict(others)
        new.update(select_metadata_values(total, counts, metadata_conf, min_ratio=DOC_METADATA_MIN_RATIO))
        existing = DocMetadataService.get_document_metadata(doc_id)
        existing = existing if isinstance(existing, dict) else {}
        return DocMetadataService.update_document_metadata(doc_id, merge_aggregated_metadata(existing, new, metadata_conf))
