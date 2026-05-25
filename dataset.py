"""PCVR Parquet dataset module (performance-tuned).

Reads raw multi-column Parquet directly and obtains feature metadata from
``schema.json``.

Optimizations:
- Pre-allocated numpy buffers to eliminate ``np.zeros`` + ``np.stack`` overhead.
- Fused padding loop over sequence domains that writes directly into a 3D buffer.
- Pre-computed column-index lookup to avoid per-row string lookups.
- ``file_system`` tensor-sharing strategy to work around ``/dev/shm`` exhaustion
  when using many DataLoader workers.
"""

import os
import logging
import random
import json
import gc

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.multiprocessing
from torch.utils.data import IterableDataset, DataLoader
from typing import Any, Dict, Iterator, List, Optional, Tuple

# numpy.typing is available since numpy >= 1.20; on older numpy fall back to a
# no-op shim so that forward-referenced annotations like ``npt.NDArray[np.int64]``
# keep working as plain strings without raising at import time.
try:
    import numpy.typing as npt  # noqa: F401
except ImportError:  # pragma: no cover
    class _NptFallback:  # type: ignore[no-redef]
        NDArray = Any

    npt = _NptFallback()  # type: ignore[assignment]


# ─────────────────────────── Feature Schema ──────────────────────────────────


class FeatureSchema:
    """Records ``(feature_id, offset, length)`` for each feature so downstream
    code can locate the segment of the flattened tensor that belongs to a
    specific feature id.

    For int features:
      - int_value: length = 1
      - int_array: length = array length
      - int_array_and_float_array: int part length
    For dense features:
      - float_value: length = 1
      - float_array: length = array length
      - int_array_and_float_array: float part length
    """

    def __init__(self) -> None:
        # Ordered list of (feature_id, offset, length).
        self.entries: List[Tuple[int, int, int]] = []
        self.total_dim: int = 0
        # Quick lookup from fid to its (offset, length).
        self._fid_to_entry: Dict[int, Tuple[int, int]] = {}

    def add(self, feature_id: int, length: int) -> None:
        """Append a feature to the schema."""
        offset = self.total_dim
        self.entries.append((feature_id, offset, length))
        self._fid_to_entry[feature_id] = (offset, length)
        self.total_dim += length

    def get_offset_length(self, feature_id: int) -> Tuple[int, int]:
        """Get ``(offset, length)`` for a feature_id."""
        return self._fid_to_entry[feature_id]

    @property
    def feature_ids(self) -> List[int]:
        """Return all feature_ids in their insertion order."""
        return [fid for fid, _, _ in self.entries]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict (for JSON dumping)."""
        return {
            'entries': self.entries,
            'total_dim': self.total_dim,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'FeatureSchema':
        """Reconstruct a :class:`FeatureSchema` from its dict form."""
        schema = cls()
        for fid, offset, length in d['entries']:
            schema.entries.append((fid, offset, length))
            schema._fid_to_entry[fid] = (offset, length)
        schema.total_dim = d['total_dim']
        return schema

    def __repr__(self) -> str:
        lines = [f"FeatureSchema(total_dim={self.total_dim}, features=["]
        for fid, offset, length in self.entries:
            lines.append(f"  fid={fid}: offset={offset}, length={length}")
        lines.append("])")
        return "\n".join(lines)

# Use filesystem-based tensor sharing (instead of /dev/shm) to avoid running
# out of shared memory when many DataLoader workers are active.
torch.multiprocessing.set_sharing_strategy('file_system')

# Time-delta bucket boundaries (64 edges -> 65 buckets: 0=padding, 1..64).
BUCKET_BOUNDARIES = np.array([
    5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60,
    120, 180, 240, 300, 360, 420, 480, 540, 600,
    900, 1200, 1500, 1800, 2100, 2400, 2700, 3000, 3300, 3600,
    5400, 7200, 9000, 10800, 12600, 14400, 16200, 18000, 19800, 21600,
    32400, 43200, 54000, 64800, 75600, 86400,
    172800, 259200, 345600, 432000, 518400, 604800,
    1123200, 1641600, 2160000, 2592000,
    4320000, 6048000, 7776000,
    11664000, 15552000,
    31536000,
], dtype=np.int64)

# Total number of time-bucket embedding slots (= number of boundaries + 1, with
# padding=0 included).
#
# This constant is uniquely determined by the length of BUCKET_BOUNDARIES; on
# the model side, ``nn.Embedding(num_embeddings=NUM_TIME_BUCKETS)`` must match
# this value exactly, otherwise an IndexError may be raised at runtime.
#
# That is why ``train.py`` / ``infer.py`` only expose the boolean flag
# ``--use_time_buckets`` and derive the concrete bucket count from here.
NUM_TIME_BUCKETS = len(BUCKET_BOUNDARIES) + 1

# Count buckets for the optional derived item-popularity feature.
# Output ids are:
#   0 = missing source id
#   1 = unseen in the training-count table
#   2..15 = count buckets according to the boundaries below
ITEM_FREQ_BUCKET_BOUNDARIES = np.array([
    1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000,
], dtype=np.int64)
ITEM_FREQ_NUM_BUCKETS = len(ITEM_FREQ_BUCKET_BOUNDARIES) + 2


def _resolve_item_freq_fid(raw_schema: Dict[str, Any], item_freq_fid: int) -> Optional[int]:
    """Pick the item feature used to build popularity buckets.

    ``-1`` means auto-select the scalar item_int feature with the largest
    declared vocab size, which is usually the most item-id-like field.
    """
    item_cols = raw_schema.get('item_int', [])
    if item_freq_fid >= 0:
        return item_freq_fid
    scalar_cols = [(fid, vs, dim) for fid, vs, dim in item_cols if int(dim) == 1]
    if not scalar_cols:
        return None
    fid, _, _ = max(scalar_cols, key=lambda x: int(x[1]))
    return int(fid)


def _log_item_freq_summary(
    fid: int,
    ids: "npt.NDArray[np.int64]",
    counts: "npt.NDArray[np.int64]",
    boundaries: "npt.NDArray[np.int64]",
    top_k: int = 20,
) -> None:
    """Log a compact diagnostic summary for item frequency statistics."""
    if ids.size == 0:
        logging.info(f"Item frequency summary: fid={fid}, no positive ids found")
        return

    total_events = int(counts.sum())
    percentiles = np.percentile(counts, [50, 75, 90, 95, 99]).astype(np.float64)
    bucket_raw = np.searchsorted(boundaries, counts, side='left')
    bucket_raw = np.clip(bucket_raw, 0, len(boundaries) - 1)
    bucket_ids = bucket_raw + 2
    bucket_hist = np.bincount(bucket_ids, minlength=len(boundaries) + 2)
    bucket_parts = [
        f"b{b}={int(bucket_hist[b])}"
        for b in range(2, len(bucket_hist))
        if bucket_hist[b] > 0
    ]

    top_n = min(top_k, ids.size)
    top_idx = np.argsort(counts)[-top_n:][::-1]
    top_parts = [
        f"{int(ids[i])}:{int(counts[i])}"
        for i in top_idx
    ]

    logging.info(
        "Item frequency summary: "
        f"fid={fid}, unique_ids={ids.size}, total_events={total_events}, "
        f"mean={float(counts.mean()):.2f}, max={int(counts.max())}, "
        f"p50={percentiles[0]:.1f}, p75={percentiles[1]:.1f}, "
        f"p90={percentiles[2]:.1f}, p95={percentiles[3]:.1f}, "
        f"p99={percentiles[4]:.1f}")
    logging.info(
        "Item frequency bucket unique-id histogram: "
        + (", ".join(bucket_parts) if bucket_parts else "empty"))
    logging.info(
        f"Top {top_n} item frequencies for fid={fid}: "
        + ", ".join(top_parts))


def build_item_freq_stats(
    rg_info: List[Tuple[str, int, int]],
    schema_path: str,
    item_freq_fid: int = -1,
    output_path: Optional[str] = None,
) -> Optional[str]:
    """Build and optionally save training-set item frequency statistics."""
    with open(schema_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    resolved_fid = _resolve_item_freq_fid(raw, item_freq_fid)
    if resolved_fid is None:
        logging.warning("No scalar item_int feature found for item frequency bucket")
        return None

    col_name = f'item_int_feats_{resolved_fid}'
    counts: Dict[int, int] = {}
    for file_path, rg_idx, _ in rg_info:
        pf = pq.ParquetFile(file_path)
        if col_name not in pf.schema_arrow.names:
            raise KeyError(f"Column {col_name} not found while building item frequency stats")
        table = pf.read_row_group(rg_idx, columns=[col_name])
        arr = table.column(col_name).combine_chunks().fill_null(0).to_numpy(
            zero_copy_only=False
        ).astype(np.int64)
        arr = arr[arr > 0]
        if arr.size == 0:
            continue
        ids, cnt = np.unique(arr, return_counts=True)
        for item_id, item_count in zip(ids.tolist(), cnt.tolist()):
            counts[int(item_id)] = counts.get(int(item_id), 0) + int(item_count)

    ids = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
    cnts = np.fromiter(counts.values(), dtype=np.int64, count=len(counts))
    if ids.size > 0:
        order = np.argsort(ids)
        ids = ids[order]
        cnts = cnts[order]
    _log_item_freq_summary(
        resolved_fid,
        ids,
        cnts,
        ITEM_FREQ_BUCKET_BOUNDARIES,
    )

    if output_path is None:
        return None
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        output_path,
        fid=np.array([resolved_fid], dtype=np.int64),
        ids=ids,
        counts=cnts,
        boundaries=ITEM_FREQ_BUCKET_BOUNDARIES,
    )
    logging.info(
        f"Item frequency stats saved to {output_path}: "
        f"fid={resolved_fid}, unique_ids={ids.size}")
    return output_path


class PCVRParquetDataset(IterableDataset):
    """PCVR dataset that reads raw multi-column Parquet directly.

    - int features: scalar or list (multi-hot); values <= 0 are mapped to 0 (padding).
    - dense features: ``list<float>``, variable-length padded up to ``max_dim``.
    - sequence features: ``list<int64>``, grouped by domain; includes side-info
      columns and an optional timestamp column (used for time-bucketing).
    - label: mapped from ``label_type == 2``.
    """

    def __init__(
        self,
        parquet_path: str,
        schema_path: str,
        batch_size: int = 256,
        seq_max_lens: Optional[Dict[str, int]] = None,
        seq_pool_max_lens: Optional[Dict[str, int]] = None,
        use_time_aware_history_sample: bool = False,
        use_dense_log_norm: bool = False,
        dense_log_norm_fids: Optional[List[int]] = None,
        dense_log_norm_scale: float = 20.0,
        shuffle: bool = True,
        buffer_batches: int = 20,
        row_group_range: Optional[Tuple[int, int]] = None,
        clip_vocab: bool = True,
        use_oov_bucket: bool = False,
        use_item_freq_bucket: bool = False,
        item_freq_fid: int = -1,
        item_freq_stats_path: Optional[str] = None,
        is_training: bool = True,
        return_meta: bool = True,
    ) -> None:
        """
        Args:
            parquet_path: either a directory containing ``*.parquet`` files or
                a single parquet file path.
            schema_path: path of the schema JSON describing feature layouts.
            batch_size: fixed batch size used for the pre-allocated buffers.
            seq_max_lens: optional per-domain override of sequence truncation,
                e.g. ``{'seq_d': 256}``. Domains not listed fall back to the
                schema default of 256.
            seq_pool_max_lens: optional per-domain longer sequence length used
                only for query-generation pooling. When empty, no extra pool
                sequence is emitted.
            use_time_aware_history_sample: if True, keep most recent behaviors
                plus a small deterministic sample from older time windows.
            use_dense_log_norm: if True, apply signed log1p scaling to selected
                high-magnitude user dense features before concatenation.
            dense_log_norm_fids: user dense fids to scale. Defaults to the
                count-like dense fids 62-66 when log norm is enabled.
            dense_log_norm_scale: denominator applied after log1p.
            shuffle: whether to shuffle within a ``buffer_batches``-sized window.
            buffer_batches: shuffle buffer size in units of batches.
            row_group_range: ``(start, end)`` slice of Row Groups; ``None`` to
                use all Row Groups.
            clip_vocab: if True, remap out-of-bound ids; if False, raise.
            use_oov_bucket: if True and clip_vocab=True, map high out-of-bound
                ids to ``vocab_size`` instead of padding 0. Embedding tables are
                already sized as ``vocab_size + 1``, so index ``vocab_size`` is
                reserved for OOV while 0 remains padding/missing.
            use_item_freq_bucket: emit a side-channel tensor containing a
                bucketized training-set frequency for a chosen item field.
            item_freq_fid: item_int fid used for frequency counting; ``-1``
                auto-selects the scalar item_int feature with the largest vocab.
            item_freq_stats_path: path to the ``.npz`` count table built from
                training data. Required when ``use_item_freq_bucket`` is True.
            is_training: if True, derive ``label`` from ``label_type == 2``;
                if False, return an all-zeros label column.
            return_meta: if True, include ``timestamp`` and ``user_id`` in the
                yielded batch. Training does not consume them, so disabling
                this avoids extra Python object transfer and GPU copies.
        """
        super().__init__()

        # Accept either a directory or a single file path.
        if os.path.isdir(parquet_path):
            import glob
            files = sorted(glob.glob(os.path.join(parquet_path, '*.parquet')))
            if not files:
                raise FileNotFoundError(f"No .parquet files in {parquet_path}")
            self._parquet_files = files
        else:
            self._parquet_files = [parquet_path]

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.buffer_batches = buffer_batches
        self.seq_pool_max_lens = seq_pool_max_lens or {}
        self.use_full_seq_pool = bool(self.seq_pool_max_lens)
        self.use_time_aware_history_sample = use_time_aware_history_sample
        self.use_dense_log_norm = use_dense_log_norm
        if dense_log_norm_fids is None:
            dense_log_norm_fids = [62, 63, 64, 65, 66]
        self.dense_log_norm_fids = set(int(fid) for fid in dense_log_norm_fids)
        self.dense_log_norm_scale = float(dense_log_norm_scale)
        if self.use_dense_log_norm and self.dense_log_norm_scale <= 0:
            raise ValueError("dense_log_norm_scale must be > 0")
        self.clip_vocab = clip_vocab
        self.use_oov_bucket = use_oov_bucket
        self.use_item_freq_bucket = use_item_freq_bucket
        self.item_freq_fid_arg = item_freq_fid
        self.item_freq_stats_path = item_freq_stats_path
        self.item_freq_enabled = False
        self.item_freq_source_fid: Optional[int] = None
        self.item_freq_source_col_idx: Optional[int] = None
        self.item_freq_ids = np.zeros(0, dtype=np.int64)
        self.item_freq_counts = np.zeros(0, dtype=np.int64)
        self.item_freq_boundaries = ITEM_FREQ_BUCKET_BOUNDARIES
        if use_item_freq_bucket:
            if not item_freq_stats_path or not os.path.exists(item_freq_stats_path):
                raise FileNotFoundError(
                    "use_item_freq_bucket=True requires a valid item_freq_stats_path")
            stats = np.load(item_freq_stats_path)
            self.item_freq_source_fid = int(stats['fid'][0])
            self.item_freq_ids = stats['ids'].astype(np.int64)
            self.item_freq_counts = stats['counts'].astype(np.int64)
            self.item_freq_boundaries = stats['boundaries'].astype(np.int64)
            self.item_freq_enabled = True
        self.is_training = is_training
        self.return_meta = return_meta
        # Out-of-bound statistics:
        #   {(group, col_idx): {'count': N, 'max': M, 'min_oob': M, 'vocab': V}}
        self._oob_stats: Dict[Tuple[str, int], Dict[str, int]] = {}

        # Build the list of Row Groups.
        self._rg_list = []
        for f in self._parquet_files:
            pf = pq.ParquetFile(f)
            for i in range(pf.metadata.num_row_groups):
                self._rg_list.append((f, i, pf.metadata.row_group(i).num_rows))

        if row_group_range is not None:
            start, end = row_group_range
            self._rg_list = self._rg_list[start:end]

        self.num_rows = sum(r[2] for r in self._rg_list)

        # Load schema.json.
        self._load_schema(schema_path, seq_max_lens or {})

        # ---- Pre-compute column index lookup ----
        pf = pq.ParquetFile(self._parquet_files[0])
        schema_names = pf.schema_arrow.names
        self._col_idx = {name: i for i, name in enumerate(schema_names)}

        # ---- Pre-allocate numpy buffers ----
        B = batch_size
        self._buf_user_int = np.zeros((B, self.user_int_schema.total_dim), dtype=np.int64)
        self._buf_item_int = np.zeros((B, self.item_int_schema.total_dim), dtype=np.int64)
        self._buf_user_dense = np.zeros((B, self.user_dense_schema.total_dim), dtype=np.float32)
        self._buf_seq = {}
        self._buf_seq_tb = {}
        self._buf_seq_lens = {}
        self._buf_seq_pool = {}
        self._buf_seq_pool_tb = {}
        self._buf_seq_pool_lens = {}
        for domain in self.seq_domains:
            max_len = self._seq_maxlen[domain]
            n_feats = len(self.sideinfo_fids[domain])
            self._buf_seq[domain] = np.zeros((B, n_feats, max_len), dtype=np.int64)
            self._buf_seq_tb[domain] = np.zeros((B, max_len), dtype=np.int64)
            self._buf_seq_lens[domain] = np.zeros(B, dtype=np.int64)
            if self.use_full_seq_pool:
                pool_len = self.seq_pool_max_lens.get(domain, max_len)
                self._buf_seq_pool[domain] = np.zeros((B, n_feats, pool_len), dtype=np.int64)
                self._buf_seq_pool_tb[domain] = np.zeros((B, pool_len), dtype=np.int64)
                self._buf_seq_pool_lens[domain] = np.zeros(B, dtype=np.int64)

        # ---- Pre-compute (col_idx, offset, vocab_size) plans for int columns ----
        self._user_int_plan = []  # [(col_idx, dim, offset, vocab_size), ...]
        offset = 0
        for fid, vs, dim in self._user_int_cols:
            ci = self._col_idx.get(f'user_int_feats_{fid}')
            self._user_int_plan.append((ci, dim, offset, vs))
            offset += dim

        self._item_int_plan = []
        offset = 0
        for fid, vs, dim in self._item_int_cols:
            ci = self._col_idx.get(f'item_int_feats_{fid}')
            self._item_int_plan.append((ci, dim, offset, vs))
            if self.item_freq_enabled and fid == self.item_freq_source_fid and dim == 1:
                self.item_freq_source_col_idx = ci
            offset += dim
        if self.item_freq_enabled and self.item_freq_source_col_idx is None:
            raise ValueError(
                f"Item frequency source fid={self.item_freq_source_fid} must be "
                f"a scalar item_int feature present in the parquet schema")

        self._user_dense_plan = []
        offset = 0
        for fid, dim in self._user_dense_cols:
            ci = self._col_idx.get(f'user_dense_feats_{fid}')
            self._user_dense_plan.append((ci, fid, dim, offset))
            offset += dim

        # Sequence column plan: {domain: ([(col_idx, feat_slot, vocab_size), ...], ts_col_idx)}
        self._seq_plan = {}
        for domain in self.seq_domains:
            prefix = self._seq_prefix[domain]
            sideinfo_fids = self.sideinfo_fids[domain]
            ts_fid = self.ts_fids[domain]
            side_plan = []
            for slot, fid in enumerate(sideinfo_fids):
                ci = self._col_idx.get(f'{prefix}_{fid}')
                vs = self.seq_vocab_sizes[domain][fid]
                side_plan.append((ci, slot, vs))
            ts_ci = self._col_idx.get(f'{prefix}_{ts_fid}') if ts_fid is not None else None
            self._seq_plan[domain] = (side_plan, ts_ci)

        logging.info(
            f"PCVRParquetDataset: {self.num_rows} rows from "
            f"{len(self._parquet_files)} file(s), batch_size={batch_size}, "
            f"buffer_batches={buffer_batches}, shuffle={shuffle}, "
            f"use_oov_bucket={use_oov_bucket}, "
            f"use_item_freq_bucket={use_item_freq_bucket}, "
            f"item_freq_fid={self.item_freq_source_fid}, "
            f"seq_pool_max_lens={self.seq_pool_max_lens}, "
            f"use_time_aware_history_sample={self.use_time_aware_history_sample}, "
            f"use_dense_log_norm={self.use_dense_log_norm}, "
            f"dense_log_norm_fids={sorted(self.dense_log_norm_fids)}")

    def _load_schema(self, schema_path: str, seq_max_lens: Dict[str, int]) -> None:
        """Populate per-group schema information from ``schema_path``."""
        with open(schema_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)

        # ---- user_int: [[fid, vocab_size, dim], ...] ----
        self._user_int_cols: List[List[int]] = raw['user_int']
        self.user_int_schema: FeatureSchema = FeatureSchema()
        self.user_int_vocab_sizes: List[int] = []
        for fid, vs, dim in self._user_int_cols:
            self.user_int_schema.add(fid, dim)
            self.user_int_vocab_sizes.extend([vs] * dim)

        # ---- item_int ----
        self._item_int_cols: List[List[int]] = raw['item_int']
        self.item_int_schema: FeatureSchema = FeatureSchema()
        self.item_int_vocab_sizes: List[int] = []
        for fid, vs, dim in self._item_int_cols:
            self.item_int_schema.add(fid, dim)
            self.item_int_vocab_sizes.extend([vs] * dim)

        # ---- user_dense: [[fid, dim], ...] ----
        self._user_dense_cols: List[List[int]] = raw['user_dense']
        self.user_dense_schema: FeatureSchema = FeatureSchema()
        for fid, dim in self._user_dense_cols:
            self.user_dense_schema.add(fid, dim)

        # ---- item_dense (empty) ----
        self.item_dense_schema: FeatureSchema = FeatureSchema()

        # ---- sequence domains ----
        self._seq_cfg: Dict[str, Dict[str, Any]] = raw['seq']
        self.seq_domains: List[str] = sorted(self._seq_cfg.keys())
        self.seq_feature_ids: Dict[str, List[int]] = {}
        self.seq_vocab_sizes: Dict[str, Dict[int, int]] = {}
        self.seq_domain_vocab_sizes: Dict[str, List[int]] = {}
        self.ts_fids: Dict[str, Optional[int]] = {}
        self.sideinfo_fids: Dict[str, List[int]] = {}
        self._seq_prefix: Dict[str, str] = {}
        self._seq_maxlen: Dict[str, int] = {}

        for domain in self.seq_domains:
            cfg = self._seq_cfg[domain]
            self._seq_prefix[domain] = cfg['prefix']
            ts_fid = cfg['ts_fid']
            self.ts_fids[domain] = ts_fid

            all_fids = [fid for fid, vs in cfg['features']]
            self.seq_feature_ids[domain] = all_fids
            self.seq_vocab_sizes[domain] = {fid: vs for fid, vs in cfg['features']}

            sideinfo = [fid for fid in all_fids if fid != ts_fid]
            self.sideinfo_fids[domain] = sideinfo
            self.seq_domain_vocab_sizes[domain] = [
                self.seq_vocab_sizes[domain][fid] for fid in sideinfo
            ]

            # max_len: from seq_max_lens arg; unspecified domains fall back to 256.
            self._seq_maxlen[domain] = seq_max_lens.get(domain, 256)

    def __len__(self) -> int:
        # Ceiling per Row Group; this is an upper bound on the true batch count.
        return sum((n + self.batch_size - 1) // self.batch_size
                   for _, _, n in self._rg_list)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        worker_info = torch.utils.data.get_worker_info()
        rg_list = self._rg_list
        if worker_info is not None and worker_info.num_workers > 1:
            rg_list = [rg for i, rg in enumerate(rg_list)
                       if i % worker_info.num_workers == worker_info.id]

        buffer: List[Dict[str, Any]] = []
        for file_path, rg_idx, _ in rg_list:
            pf = pq.ParquetFile(file_path)
            for batch in pf.iter_batches(batch_size=self.batch_size, row_groups=[rg_idx]):
                batch_dict = self._convert_batch(batch)
                if self.shuffle and self.buffer_batches > 1:
                    buffer.append(batch_dict)
                    if len(buffer) >= self.buffer_batches:
                        yield from self._flush_buffer(buffer)
                        buffer = []
                else:
                    yield batch_dict

        if buffer:
            yield from self._flush_buffer(buffer)

        del buffer
        gc.collect()

    def _flush_buffer(
        self, buffer: List[Dict[str, Any]]
    ) -> Iterator[Dict[str, Any]]:
        """Concatenate the buffered batches, shuffle at the row level, then
        re-slice and yield batch-sized chunks.
        """
        merged: Dict[str, torch.Tensor] = {}
        non_tensor_keys: Dict[str, Any] = {}
        for k in buffer[0].keys():
            if isinstance(buffer[0][k], torch.Tensor):
                merged[k] = torch.cat([b[k] for b in buffer], dim=0)
            else:
                non_tensor_keys[k] = buffer[0][k]
        total_rows = merged['label'].shape[0]
        rand_idx = torch.randperm(total_rows) if self.shuffle else torch.arange(total_rows)
        for i in range(0, total_rows, self.batch_size):
            end = min(i + self.batch_size, total_rows)
            batch: Dict[str, Any] = {k: v[rand_idx[i:end]] for k, v in merged.items()}
            batch.update(non_tensor_keys)
            yield batch
        del merged
        buffer.clear()

    # ---- Helpers ----

    def _record_oob(
        self,
        group: str,
        col_idx: int,
        arr: "npt.NDArray[np.int64]",
        vocab_size: int,
    ) -> None:
        """Record out-of-bound indices and optionally remap them.

        Values <= 0 are handled before this helper and remain padding. High
        OOV values can either collapse to padding 0 or use the reserved final
        embedding row ``vocab_size``.
        """
        oob_mask = arr >= vocab_size
        if not oob_mask.any():
            return
        key = (group, col_idx)
        oob_vals = arr[oob_mask]
        n = int(oob_mask.sum())
        mx = int(oob_vals.max())
        mn = int(oob_vals.min())
        if key in self._oob_stats:
            s = self._oob_stats[key]
            s['count'] += n
            s['max'] = max(s['max'], mx)
            s['min_oob'] = min(s['min_oob'], mn)
        else:
            self._oob_stats[key] = {
                'count': n, 'max': mx, 'min_oob': mn, 'vocab': vocab_size,
            }
        if self.clip_vocab:
            arr[oob_mask] = vocab_size if self.use_oov_bucket else 0
        else:
            raise ValueError(
                f"{group} col_idx={col_idx}: {n} values out of range "
                f"[0, {vocab_size}), actual=[{mn}, {mx}]. "
                f"Use clip_vocab=True to clip or fix schema.json")

    def dump_oob_stats(self, path: Optional[str] = None) -> None:
        """Dump out-of-bound statistics to a file if ``path`` is provided,
        otherwise to ``logging.info``.
        """
        if not self._oob_stats:
            logging.info("No out-of-bound values detected.")
            return
        lines = ["=== Out-of-Bound Stats ==="]
        for (group, ci), s in sorted(self._oob_stats.items()):
            direction = "TOO_HIGH" if s['min_oob'] >= s['vocab'] else "TOO_LOW"
            lines.append(
                f"  {group} col_idx={ci}: vocab={s['vocab']}, "
                f"oob_count={s['count']}, range=[{s['min_oob']}, {s['max']}], "
                f"{direction}")
        msg = "\n".join(lines)
        if path:
            with open(path, 'w') as f:
                f.write(msg + "\n")
            logging.info(f"OOB stats written to {path}")
        else:
            logging.info(msg)

    def _pad_varlen_int_column(
        self,
        arrow_col: "pa.ListArray",
        max_len: int,
        B: int,
    ) -> Tuple["npt.NDArray[np.int64]", "npt.NDArray[np.int64]"]:
        """Pad an Arrow ``ListArray`` of ints to shape ``[B, max_len]``.

        Values <= 0 are mapped to 0 (padding). Note: the raw data contains -1
        (missing); currently treated the same way as 0 (padding).

        Returns:
            A tuple ``(padded, lengths)`` where ``padded`` has shape
            ``[B, max_len]`` and ``lengths`` has shape ``[B]``.
        """
        offsets = arrow_col.offsets.to_numpy()
        values = arrow_col.values.to_numpy()

        padded = np.zeros((B, max_len), dtype=np.int64)
        lengths = np.zeros(B, dtype=np.int64)

        for i in range(B):
            start, end = int(offsets[i]), int(offsets[i + 1])
            raw_len = end - start
            if raw_len <= 0:
                continue
            use_len = min(raw_len, max_len)
            padded[i, :use_len] = values[start:start + use_len]
            lengths[i] = use_len

        padded[padded <= 0] = 0
        return padded, lengths

    # Backwards-compatible alias kept for bench_raw_dataset.py and other
    # external callers that pre-date the rename. New code should call
    # `_pad_varlen_int_column` directly.
    _pad_varlen_column = _pad_varlen_int_column

    def _select_seq_indices(
        self,
        domain: str,
        raw_len: int,
        max_len: int,
        now_ts: int,
        ts_values: Optional["npt.NDArray[np.int64]"],
    ) -> "npt.NDArray[np.int64]":
        if raw_len <= 0:
            return np.empty(0, dtype=np.int64)
        if (
            not self.use_time_aware_history_sample
            or raw_len <= max_len
            or ts_values is None
        ):
            return np.arange(min(raw_len, max_len), dtype=np.int64)

        if domain in ('seq_a', 'seq_b'):
            recent_keep = min(224, max_len)
            target_min = 30 * 86400
            target_max = 10**12
        elif domain == 'seq_c':
            recent_keep = min(480, max_len)
            target_min = 30 * 86400
            target_max = 10**12
        elif domain == 'seq_d':
            recent_keep = min(448, max_len)
            target_min = 7 * 86400
            target_max = 30 * 86400
        else:
            return np.arange(min(raw_len, max_len), dtype=np.int64)

        recent_keep = min(recent_keep, raw_len)
        hist_keep = max_len - recent_keep
        if hist_keep <= 0:
            return np.arange(recent_keep, dtype=np.int64)

        recent_idx = np.arange(recent_keep, dtype=np.int64)
        ts = ts_values[:raw_len]
        delta = np.maximum(int(now_ts) - ts, 0)
        positions = np.arange(raw_len, dtype=np.int64)
        candidates = positions[
            (positions >= recent_keep)
            & (delta >= target_min)
            & (delta < target_max)
        ]

        if candidates.size < hist_keep:
            rest = positions[positions >= recent_keep]
            if rest.size > candidates.size:
                candidates = rest

        if candidates.size == 0:
            return np.arange(min(raw_len, max_len), dtype=np.int64)

        take = min(hist_keep, candidates.size)
        sample_pos = np.linspace(0, candidates.size - 1, take)
        hist_idx = candidates[np.round(sample_pos).astype(np.int64)]
        idx = np.unique(np.concatenate([recent_idx, hist_idx]))
        idx.sort()
        if idx.size > max_len:
            idx = idx[:max_len]
        return idx.astype(np.int64, copy=False)

    def _pad_varlen_float_column(
        self,
        arrow_col: "pa.ListArray",
        max_dim: int,
        B: int,
    ) -> "npt.NDArray[np.float32]":
        """Pad an Arrow ``ListArray<float>`` to shape ``[B, max_dim]``."""
        offsets = arrow_col.offsets.to_numpy()
        values = arrow_col.values.to_numpy()

        padded = np.zeros((B, max_dim), dtype=np.float32)

        for i in range(B):
            start, end = int(offsets[i]), int(offsets[i + 1])
            raw_len = end - start
            if raw_len <= 0:
                continue
            use_len = min(raw_len, max_dim)
            padded[i, :use_len] = values[start:start + use_len]

        return padded

    def _map_item_freq_bucket(
        self,
        item_ids: "npt.NDArray[np.int64]",
    ) -> "npt.NDArray[np.int64]":
        """Map item ids to bucketized training-set frequencies."""
        buckets = np.zeros(item_ids.shape[0], dtype=np.int64)
        valid = item_ids > 0
        if not valid.any():
            return buckets

        ids = item_ids[valid]
        if self.item_freq_ids.size == 0:
            buckets[valid] = 1
            return buckets
        pos = np.searchsorted(self.item_freq_ids, ids)
        found = (
            (pos < self.item_freq_ids.size)
            & (self.item_freq_ids[np.minimum(pos, self.item_freq_ids.size - 1)] == ids)
        )
        counts = np.zeros(ids.shape[0], dtype=np.int64)
        if found.any():
            counts[found] = self.item_freq_counts[pos[found]]

        valid_buckets = np.ones(ids.shape[0], dtype=np.int64)
        seen = counts > 0
        if seen.any():
            raw = np.searchsorted(
                self.item_freq_boundaries,
                counts[seen],
                side='left',
            )
            raw = np.clip(raw, 0, len(self.item_freq_boundaries) - 1)
            valid_buckets[seen] = raw + 2
        buckets[valid] = valid_buckets
        return buckets

    def _convert_batch(self, batch: "pa.RecordBatch") -> Dict[str, Any]:
        """Convert an Arrow RecordBatch into a training-ready dict of tensors."""
        B = batch.num_rows

        # ---- meta ----
        timestamps = batch.column(self._col_idx['timestamp']).to_numpy().astype(np.int64)
        if self.is_training:
            labels = (batch.column(self._col_idx['label_type']).fill_null(0)
                      .to_numpy(zero_copy_only=False).astype(np.int64) == 2).astype(np.int64)
        else:
            labels = np.zeros(B, dtype=np.int64)
        user_ids = (
            batch.column(self._col_idx['user_id']).to_pylist()
            if self.return_meta else None
        )

        # ---- user_int: write into pre-allocated buffer ----
        # Note: null -> 0 (via fill_null), -1 -> 0 (via arr<=0); missing values
        # are treated the same as padding. Features with vs==0 have no vocab
        # information and are forced to 0 on the dataset side so that the
        # model's 1-slot Embedding (created for vs=0) is never indexed out of
        # range.
        user_int = self._buf_user_int[:B]
        user_int[:] = 0
        for ci, dim, offset, vs in self._user_int_plan:
            col = batch.column(ci)
            if dim == 1:
                arr = col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
                arr[arr <= 0] = 0
                if vs > 0:
                    self._record_oob('user_int', ci, arr, vs)
                else:
                    arr[:] = 0
                user_int[:, offset] = arr
            else:
                padded, _ = self._pad_varlen_int_column(col, dim, B)
                if vs > 0:
                    self._record_oob('user_int', ci, padded, vs)
                else:
                    padded[:] = 0
                user_int[:, offset:offset + dim] = padded

        # ---- item_int ----
        item_int = self._buf_item_int[:B]
        item_int[:] = 0
        item_freq_src = None
        for ci, dim, offset, vs in self._item_int_plan:
            col = batch.column(ci)
            if dim == 1:
                arr = col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
                arr[arr <= 0] = 0
                if self.item_freq_enabled and ci == self.item_freq_source_col_idx:
                    item_freq_src = arr.copy()
                if vs > 0:
                    self._record_oob('item_int', ci, arr, vs)
                else:
                    arr[:] = 0
                item_int[:, offset] = arr
            else:
                padded, _ = self._pad_varlen_int_column(col, dim, B)
                if vs > 0:
                    self._record_oob('item_int', ci, padded, vs)
                else:
                    padded[:] = 0
                item_int[:, offset:offset + dim] = padded
        if self.item_freq_enabled:
            if item_freq_src is None:
                item_freq_src = np.zeros(B, dtype=np.int64)
            item_freq_bucket = self._map_item_freq_bucket(item_freq_src)
        else:
            item_freq_bucket = None

        # ---- user_dense ----
        user_dense = self._buf_user_dense[:B]
        user_dense[:] = 0
        for ci, fid, dim, offset in self._user_dense_plan:
            col = batch.column(ci)
            padded = self._pad_varlen_float_column(col, dim, B)
            if self.use_dense_log_norm and int(fid) in self.dense_log_norm_fids:
                padded = (
                    np.sign(padded)
                    * np.log1p(np.abs(padded))
                    / self.dense_log_norm_scale
                ).astype(np.float32)
            user_dense[:, offset:offset + dim] = padded

        result = {
            'user_int_feats': torch.from_numpy(user_int.copy()),
            'user_dense_feats': torch.from_numpy(user_dense.copy()),
            'item_int_feats': torch.from_numpy(item_int.copy()),
            'item_dense_feats': torch.zeros(B, 0, dtype=torch.float32),
            'meta_timestamp': torch.from_numpy(timestamps.copy()),
            'label': torch.from_numpy(labels),
            '_seq_domains': self.seq_domains,
        }
        if self.return_meta:
            result['timestamp'] = torch.from_numpy(timestamps)
            result['user_id'] = user_ids
        if item_freq_bucket is not None:
            result['item_freq_bucket'] = torch.from_numpy(item_freq_bucket.copy())

        # ---- Sequence features: fused padding directly into the 3D buffer ----
        for domain in self.seq_domains:
            max_len = self._seq_maxlen[domain]
            side_plan, ts_ci = self._seq_plan[domain]

            # Write directly into the pre-allocated 3D buffer.
            out = self._buf_seq[domain][:B]
            out[:] = 0
            lengths = self._buf_seq_lens[domain][:B]
            lengths[:] = 0

            # Fused path: first collect (offsets, values, vocab_size, col_idx)
            # for every side-info column, then fill the buffer in a single pass.
            col_data = []
            for ci, slot, vs in side_plan:
                col = batch.column(ci)
                col_data.append((col.offsets.to_numpy(), col.values.to_numpy(), vs, ci))

            ts_offs = None
            ts_vals = None
            selected_indices = None
            if ts_ci is not None:
                ts_col = batch.column(ts_ci)
                ts_offs = ts_col.offsets.to_numpy()
                ts_vals = ts_col.values.to_numpy()
                selected_indices = []
                for i in range(B):
                    s = int(ts_offs[i])
                    e = int(ts_offs[i + 1])
                    selected_indices.append(
                        self._select_seq_indices(
                            domain,
                            e - s,
                            max_len,
                            int(timestamps[i]),
                            ts_vals[s:e],
                        )
                    )

            for c, (offs, vals, vs, ci) in enumerate(col_data):
                for i in range(B):
                    s = int(offs[i])
                    e = int(offs[i + 1])
                    rl = e - s
                    if rl <= 0:
                        continue
                    if selected_indices is None:
                        idx = np.arange(min(rl, max_len), dtype=np.int64)
                    else:
                        idx = selected_indices[i]
                    ul = min(idx.size, max_len)
                    if ul <= 0:
                        continue
                    out[i, c, :ul] = vals[s + idx[:ul]]
                    if ul > lengths[i]:
                        lengths[i] = ul

            # Values <= 0 -> 0.
            out[out <= 0] = 0

            # Check out-of-bound values per feature's vocab_size.
            # vs==0 means no vocab info; force the whole slice to 0 so that
            # the model's 1-slot Embedding is never indexed out of range.
            for c, (_, _, vs, ci) in enumerate(col_data):
                slice_c = out[:, c, :]
                if vs > 0:
                    self._record_oob(f'seq_{domain}', ci, slice_c, vs)
                else:
                    slice_c[:] = 0

            result[domain] = torch.from_numpy(out.copy())
            result[f'{domain}_len'] = torch.from_numpy(lengths.copy())

            # Time bucketing and continuous timestamp features.
            time_bucket = self._buf_seq_tb[domain][:B]
            time_bucket[:] = 0
            time_delta = np.zeros((B, max_len), dtype=np.float32)
            ts_padded = np.zeros((B, max_len), dtype=np.int64)
            if ts_ci is not None and ts_offs is not None and ts_vals is not None:
                for i in range(B):
                    s = int(ts_offs[i])
                    e = int(ts_offs[i + 1])
                    rl = e - s
                    if rl <= 0:
                        continue
                    if selected_indices is None:
                        idx = np.arange(min(rl, max_len), dtype=np.int64)
                    else:
                        idx = selected_indices[i]
                    ul = min(idx.size, max_len)
                    if ul <= 0:
                        continue
                    ts_padded[i, :ul] = ts_vals[s + idx[:ul]]

                ts_expanded = timestamps.reshape(-1, 1)
                time_diff = np.maximum(ts_expanded - ts_padded, 0)
                time_delta[:] = time_diff.astype(np.float32)
                # np.searchsorted returns values in [0, len(BUCKET_BOUNDARIES)].
                # After +1 the nominal range is [1, len(BUCKET_BOUNDARIES)+1];
                # the upper bound only appears when time_diff exceeds the
                # largest boundary (~1 year) and would index past
                # nn.Embedding(NUM_TIME_BUCKETS=len(BUCKET_BOUNDARIES)+1).
                # Clip raw result to [0, len(BUCKET_BOUNDARIES)-1] so the final
                # bucket id (after +1) stays within [1, len(BUCKET_BOUNDARIES)]
                # and is always a valid Embedding index. Time-diffs beyond the
                # largest boundary collapse into the last bucket.
                raw_buckets = np.clip(
                    np.searchsorted(BUCKET_BOUNDARIES, time_diff.ravel()),
                    0, len(BUCKET_BOUNDARIES) - 1,
                )
                buckets = raw_buckets.reshape(B, max_len) + 1
                buckets[ts_padded == 0] = 0
                time_bucket[:] = buckets
                time_delta[ts_padded == 0] = 0

            result[f'{domain}_time_bucket'] = torch.from_numpy(time_bucket.copy())
            result[f'{domain}_time_delta'] = torch.from_numpy(time_delta.copy())
            result[f'{domain}_timestamp'] = torch.from_numpy(ts_padded.copy())

            if self.use_full_seq_pool:
                pool_max_len = self.seq_pool_max_lens.get(domain, max_len)
                pool_out = self._buf_seq_pool[domain][:B]
                pool_out[:] = 0
                pool_lengths = self._buf_seq_pool_lens[domain][:B]
                pool_lengths[:] = 0

                for c, (offs, vals, vs, ci) in enumerate(col_data):
                    for i in range(B):
                        s = int(offs[i])
                        e = int(offs[i + 1])
                        rl = e - s
                        if rl <= 0:
                            continue
                        ul = min(rl, pool_max_len)
                        pool_out[i, c, :ul] = vals[s:s + ul]
                        if ul > pool_lengths[i]:
                            pool_lengths[i] = ul

                pool_out[pool_out <= 0] = 0
                for c, (_, _, vs, ci) in enumerate(col_data):
                    slice_c = pool_out[:, c, :]
                    if vs > 0:
                        self._record_oob(f'seq_pool_{domain}', ci, slice_c, vs)
                    else:
                        slice_c[:] = 0

                result[f'{domain}_pool'] = torch.from_numpy(pool_out.copy())
                result[f'{domain}_pool_len'] = torch.from_numpy(pool_lengths.copy())

                pool_time_bucket = self._buf_seq_pool_tb[domain][:B]
                pool_time_bucket[:] = 0
                pool_time_delta = np.zeros((B, pool_max_len), dtype=np.float32)
                pool_ts_padded = np.zeros((B, pool_max_len), dtype=np.int64)
                if ts_ci is not None:
                    ts_col = batch.column(ts_ci)
                    ts_offs = ts_col.offsets.to_numpy()
                    ts_vals = ts_col.values.to_numpy()
                    for i in range(B):
                        s = int(ts_offs[i])
                        e = int(ts_offs[i + 1])
                        rl = e - s
                        if rl <= 0:
                            continue
                        ul = min(rl, pool_max_len)
                        pool_ts_padded[i, :ul] = ts_vals[s:s + ul]

                    ts_expanded = timestamps.reshape(-1, 1)
                    pool_time_diff = np.maximum(ts_expanded - pool_ts_padded, 0)
                    pool_time_delta[:] = pool_time_diff.astype(np.float32)
                    raw_buckets = np.clip(
                        np.searchsorted(BUCKET_BOUNDARIES, pool_time_diff.ravel()),
                        0, len(BUCKET_BOUNDARIES) - 1,
                    )
                    buckets = raw_buckets.reshape(B, pool_max_len) + 1
                    buckets[pool_ts_padded == 0] = 0
                    pool_time_bucket[:] = buckets
                    pool_time_delta[pool_ts_padded == 0] = 0

                result[f'{domain}_pool_time_bucket'] = torch.from_numpy(pool_time_bucket.copy())
                result[f'{domain}_pool_time_delta'] = torch.from_numpy(pool_time_delta.copy())
                result[f'{domain}_pool_timestamp'] = torch.from_numpy(pool_ts_padded.copy())

        return result


def get_pcvr_data(
    data_dir: str,
    schema_path: str,
    batch_size: int = 256,
    valid_ratio: float = 0.1,
    train_ratio: float = 1.0,
    num_workers: int = 16,
    valid_num_workers: int = 0,
    prefetch_factor: int = 2,
    buffer_batches: int = 20,
    shuffle_train: bool = True,
    seed: int = 42,
    clip_vocab: bool = True,
    use_oov_bucket: bool = False,
    use_item_freq_bucket: bool = False,
    item_freq_fid: int = -1,
    item_freq_stats_path: Optional[str] = None,
    seq_max_lens: Optional[Dict[str, int]] = None,
    seq_pool_max_lens: Optional[Dict[str, int]] = None,
    use_time_aware_history_sample: bool = False,
    use_dense_log_norm: bool = False,
    dense_log_norm_fids: Optional[List[int]] = None,
    dense_log_norm_scale: float = 20.0,
    return_meta: bool = False,
    **kwargs: Any,
) -> Tuple[DataLoader, DataLoader, PCVRParquetDataset]:
    """Create train / valid DataLoaders from raw multi-column Parquet files.

    The validation split is taken as the last ``valid_ratio`` fraction of Row
    Groups (in the file order returned by ``glob``).

    Returns:
        A tuple ``(train_loader, valid_loader, train_dataset)``. The third
        element is returned so the caller can access the feature schema
        (``user_int_schema``, ``item_int_schema``, ...) needed to construct
        the model.
    """
    random.seed(seed)

    import glob as _glob
    pq_files = sorted(_glob.glob(os.path.join(data_dir, '*.parquet')))

    rg_info = []
    for f in pq_files:
        pf = pq.ParquetFile(f)
        for i in range(pf.metadata.num_row_groups):
            rg_info.append((f, i, pf.metadata.row_group(i).num_rows))
    total_rgs = len(rg_info)

    n_valid_rgs = max(1, int(total_rgs * valid_ratio))
    n_train_rgs = total_rgs - n_valid_rgs

    # train_ratio: use only the first N% of the training Row Groups.
    if train_ratio < 1.0:
        n_train_rgs = max(1, int(n_train_rgs * train_ratio))
        logging.info(f"train_ratio={train_ratio}: using {n_train_rgs} train Row Groups")

    train_rows = sum(r[2] for r in rg_info[:n_train_rgs])
    valid_rows = sum(r[2] for r in rg_info[n_train_rgs:])

    logging.info(f"Row Group split: {n_train_rgs} train ({train_rows} rows), "
                 f"{n_valid_rgs} valid ({valid_rows} rows)")

    if use_item_freq_bucket:
        if not item_freq_stats_path:
            item_freq_stats_path = os.path.join(data_dir, 'item_freq_stats.npz')
        item_freq_stats_path = build_item_freq_stats(
            rg_info[:n_train_rgs],
            schema_path=schema_path,
            item_freq_fid=item_freq_fid,
            output_path=item_freq_stats_path,
        )
        if item_freq_stats_path is None:
            raise ValueError("Failed to build item frequency stats")

    train_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        seq_pool_max_lens=seq_pool_max_lens,
        use_time_aware_history_sample=use_time_aware_history_sample,
        use_dense_log_norm=use_dense_log_norm,
        dense_log_norm_fids=dense_log_norm_fids,
        dense_log_norm_scale=dense_log_norm_scale,
        shuffle=shuffle_train,
        buffer_batches=buffer_batches,
        row_group_range=(0, n_train_rgs),
        clip_vocab=clip_vocab,
        use_oov_bucket=use_oov_bucket,
        use_item_freq_bucket=use_item_freq_bucket,
        item_freq_fid=item_freq_fid,
        item_freq_stats_path=item_freq_stats_path,
        return_meta=return_meta,
    )

    if prefetch_factor < 1:
        raise ValueError(f"prefetch_factor must be >= 1, got {prefetch_factor}")

    use_cuda = torch.cuda.is_available()
    _train_kw = {}
    if num_workers > 0:
        _train_kw['persistent_workers'] = True
        _train_kw['prefetch_factor'] = prefetch_factor

    train_loader = DataLoader(
        train_dataset, batch_size=None,
        num_workers=num_workers, pin_memory=use_cuda, **_train_kw,
    )

    valid_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        seq_pool_max_lens=seq_pool_max_lens,
        use_time_aware_history_sample=use_time_aware_history_sample,
        use_dense_log_norm=use_dense_log_norm,
        dense_log_norm_fids=dense_log_norm_fids,
        dense_log_norm_scale=dense_log_norm_scale,
        shuffle=False,
        buffer_batches=0,
        row_group_range=(n_train_rgs, total_rgs),
        clip_vocab=clip_vocab,
        use_oov_bucket=use_oov_bucket,
        use_item_freq_bucket=use_item_freq_bucket,
        item_freq_fid=item_freq_fid,
        item_freq_stats_path=item_freq_stats_path,
        return_meta=return_meta,
    )
    _valid_kw = {}
    if valid_num_workers > 0:
        _valid_kw['persistent_workers'] = True
        _valid_kw['prefetch_factor'] = prefetch_factor
    valid_loader = DataLoader(
        valid_dataset, batch_size=None,
        num_workers=valid_num_workers, pin_memory=use_cuda, **_valid_kw,
    )

    logging.info(f"Parquet train: {train_rows} rows, valid: {valid_rows} rows, "
                 f"batch_size={batch_size}, buffer_batches={buffer_batches}, "
                 f"num_workers={num_workers}, valid_num_workers={valid_num_workers}, "
                 f"prefetch_factor={prefetch_factor}, return_meta={return_meta}, "
                 f"use_oov_bucket={use_oov_bucket}, "
                 f"use_item_freq_bucket={use_item_freq_bucket}, "
                 f"item_freq_stats_path={item_freq_stats_path}, "
                 f"seq_pool_max_lens={seq_pool_max_lens}, "
                 f"use_time_aware_history_sample={use_time_aware_history_sample}, "
                 f"use_dense_log_norm={use_dense_log_norm}, "
                 f"dense_log_norm_fids={dense_log_norm_fids}")

    return train_loader, valid_loader, train_dataset
