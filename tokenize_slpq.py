"""
tokenize.py — SLPQ (Spectral Load Product Quantization) tokenization pipeline.

Produces all artifacts required by train.py and infer.py:

  <output_dir>/
    all_item_seqs.json          user → [item, ...] sequences
    id_mapping.json             item2id, id2item, user2id, id2user
    metadata.sentence.json      item → metadata sentence
    {model}_raw_d{dim}.sent_emb    raw sentence embeddings (float32 binary)
    {model}_pca{pca}.sent_emb      PCA-reduced embeddings (float32 binary)
    {model}_pca{pca}_{quant}.sem_ids   codebook-ID assignments (JSON)
    item_id2tokens_{tag}.npy        item_id → token array  [N, n_digit]
    tokens2item_{tag}.pkl           tuple(tokens) → item_id
    manifest.json               tag names for train.py / infer.py

Depends on: sentence-transformers, faiss-cpu (or faiss-gpu), scikit-learn,
            numpy, torch (for device query), tqdm, requests
"""

import argparse
import ast
import gzip
import html
import json
import logging
import math
import os
import pickle
import re
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np
import requests
from tqdm import tqdm

logger = logging.getLogger('tokenize_slpq')


def setup_logger(log_file: str):
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    fmt = logging.Formatter('%(asctime)s  %(levelname)-7s  %(message)s',
                            datefmt='%Y-%m-%d %H:%M:%S')
    logging.basicConfig(level=logging.INFO, handlers=[])
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)
    fh = logging.FileHandler(log_file, mode='a')
    fh.setFormatter(fmt)
    root.addHandler(fh)
    logger.info(f'Log file: {log_file}')


# ---------------------------------------------------------------------------
# Text cleaning (mirrors genrec.utils.clean_text)
# ---------------------------------------------------------------------------

def _list_to_str(v):
    if isinstance(v, list):
        return ', '.join(map(str, v))
    return str(v) if not isinstance(v, str) else v


def clean_text(raw_text: str) -> str:
    text = _list_to_str(raw_text)
    text = html.unescape(text).strip()
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'[\n\t]', ' ', text)
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'[^\x00-\x7F]', ' ', text)
    return text


# ---------------------------------------------------------------------------
# Download helper
# ---------------------------------------------------------------------------

def _get_remote_size(url: str) -> int:
    """Return Content-Length of url via HEAD, or 0 if unavailable."""
    try:
        r = requests.head(url, timeout=15, allow_redirects=True)
        return int(r.headers.get('content-length', 0))
    except Exception:
        return 0


def _download_if_needed(url: str, path: str) -> None:
    """Skip download if local file matches remote content-length."""
    remote_size = _get_remote_size(url)
    if remote_size > 0 and os.path.exists(path):
        local_size = os.path.getsize(path)
        if local_size == remote_size:
            logger.info(f'{os.path.basename(path)} already complete ({local_size / 1e6:.1f} MB) — skipping')
            return
        elif local_size > 0:
            logger.info(f'{os.path.basename(path)} partial ({local_size / 1e6:.1f} / {remote_size / 1e6:.1f} MB) — resuming')
    download_file(url, path)


def download_file(url: str, path: str, max_retries: int = 5) -> None:
    """Download url to path with HTTP Range resume and retry on connection errors."""
    import time

    fname = os.path.basename(path)
    for attempt in range(1, max_retries + 1):
        existing = os.path.getsize(path) if os.path.exists(path) else 0
        headers  = {'Range': f'bytes={existing}-'} if existing > 0 else {}

        try:
            resp = requests.get(url, stream=True, headers=headers, timeout=60)
        except requests.exceptions.ConnectionError as e:
            logger.warning(f'[attempt {attempt}/{max_retries}] Connection error: {e}')
            if attempt < max_retries:
                time.sleep(5 * attempt)
                continue
            raise

        if resp.status_code == 416:
            # server says range not satisfiable — file may already be complete
            logger.info(f'{fname} already fully downloaded (416 Range Not Satisfiable)')
            return
        if resp.status_code not in (200, 206):
            raise RuntimeError(f'Download failed ({resp.status_code}): {url}')

        total_from_header = int(resp.headers.get('content-length', 0))
        total = existing + total_from_header if resp.status_code == 206 else total_from_header

        if attempt == 1 and existing == 0:
            logger.info(f'Downloading {fname}  ({total / 1e6:.1f} MB)')
        elif existing > 0:
            logger.info(f'Resuming {fname} from {existing / 1e6:.1f} MB  '
                        f'(attempt {attempt}/{max_retries})')

        mode = 'ab' if resp.status_code == 206 else 'wb'
        try:
            with open(path, mode) as f, \
                 tqdm(total=total, initial=existing, unit='B', unit_scale=True,
                      desc=fname, file=sys.stdout) as bar:
                for chunk in resp.iter_content(1 << 20):
                    f.write(chunk)
                    bar.update(len(chunk))
        except (requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ConnectionError) as e:
            logger.warning(f'[attempt {attempt}/{max_retries}] Download interrupted: {e}')
            if attempt < max_retries:
                time.sleep(5 * attempt)
                continue
            raise

        # verify completeness
        final_size = os.path.getsize(path)
        if total > 0 and final_size < total:
            logger.warning(f'[attempt {attempt}/{max_retries}] Incomplete: '
                           f'{final_size}/{total} bytes. Retrying …')
            if attempt < max_retries:
                time.sleep(5 * attempt)
                continue
            raise RuntimeError(f'Download incomplete after {max_retries} attempts: {path}')

        logger.info(f'Download complete: {path}  ({final_size / 1e6:.1f} MB)')
        return

    raise RuntimeError(f'Download failed after {max_retries} attempts: {url}')


# ---------------------------------------------------------------------------
# Raw data parsing
# ---------------------------------------------------------------------------

def _parse_gz(path: str):
    with gzip.open(path, 'rt', encoding='utf-8') as g:
        for line in g:
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except Exception:
                try:
                    yield ast.literal_eval(s)
                except Exception:
                    continue


def load_reviews(gz_path: str) -> list:
    logger.info('Loading reviews …')
    reviews = []
    for inter in _parse_gz(gz_path):
        reviews.append((inter['reviewerID'], inter['asin'], int(inter['unixReviewTime'])))
    return reviews


def build_item_seqs(reviews: list) -> dict:
    seqs = defaultdict(list)
    for user, item, ts in reviews:
        seqs[user].append((item, ts))
    return {u: [x[0] for x in sorted(v, key=lambda x: x[1])] for u, v in seqs.items()}


def remap_ids(item_seqs: dict) -> tuple:
    """Returns (all_item_seqs, id_mapping) with 1-indexed IDs; 0 = PAD."""
    user2id = {'[PAD]': 0}
    id2user = ['[PAD]']
    item2id = {'[PAD]': 0}
    id2item = ['[PAD]']
    all_item_seqs = {}

    for user, items in item_seqs.items():
        if user not in user2id:
            user2id[user] = len(id2user)
            id2user.append(user)
        row = []
        for item in items:
            if item not in item2id:
                item2id[item] = len(id2item)
                id2item.append(item)
            row.append(item)
        all_item_seqs[user] = row

    id_mapping = {'user2id': user2id, 'id2user': id2user,
                  'item2id': item2id, 'id2item': id2item}
    return all_item_seqs, id_mapping


def process_reviews(raw_gz: str, processed_dir: str) -> tuple:
    seq_path = os.path.join(processed_dir, 'all_item_seqs.json')
    map_path = os.path.join(processed_dir, 'id_mapping.json')

    if os.path.exists(seq_path) and os.path.exists(map_path):
        logger.info('Reviews already processed; loading cached files.')
        with open(seq_path) as f:
            all_item_seqs = json.load(f)
        with open(map_path) as f:
            id_mapping = json.load(f)
        return all_item_seqs, id_mapping

    logger.info('Processing reviews …')
    reviews   = load_reviews(raw_gz)
    item_seqs = build_item_seqs(reviews)
    all_item_seqs, id_mapping = remap_ids(item_seqs)

    with open(seq_path, 'w') as f:
        json.dump(all_item_seqs, f)
    with open(map_path, 'w') as f:
        json.dump(id_mapping, f)
    return all_item_seqs, id_mapping


# ---------------------------------------------------------------------------
# Metadata processing
# ---------------------------------------------------------------------------

def _sent_process(raw) -> str:
    if isinstance(raw, float):
        return str(raw)
    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        parts = []
        for v1 in raw:
            for v in v1:
                c = clean_text(v).strip()
                if c:
                    parts.append(c.rstrip('.'))
        return ', '.join(parts)
    if isinstance(raw, list):
        parts = [clean_text(v).strip().rstrip('.') for v in raw if clean_text(v).strip()]
        return ', '.join(parts)
    return clean_text(raw).strip().rstrip('.')


def extract_meta_sentences(metadata: dict) -> dict:
    logger.info('Extracting metadata sentences …')
    item2meta = {}
    for item, meta in tqdm(metadata.items()):
        parts = []
        for feat, label in [('title', 'Title'), ('price', 'Price'), ('brand', 'Brand'),
                             ('categories', 'Category'), ('feature', 'Features'),
                             ('description', 'Description')]:
            if meta.get(feat):
                val = _sent_process(meta[feat])
                if val.strip():
                    suffix = '.' if not val.endswith('.') else ''
                    parts.append(f'{label}: {val}{suffix}')
        item2meta[item] = ' '.join(parts)
    return item2meta


def process_metadata(meta_gz: str, item2id: dict, processed_dir: str) -> dict:
    out_path = os.path.join(processed_dir, 'metadata.sentence.json')
    if os.path.exists(out_path):
        logger.info('Metadata already processed; loading cached file.')
        with open(out_path) as f:
            return json.load(f)

    logger.info('Loading raw metadata …')
    item_asins = set(item2id.keys())
    raw_meta = {}
    for info in tqdm(_parse_gz(meta_gz)):
        asin = info.get('asin')
        if asin in item_asins:
            raw_meta[asin] = info

    item2meta = extract_meta_sentences(raw_meta)
    with open(out_path, 'w') as f:
        json.dump(item2meta, f)
    return item2meta


# ---------------------------------------------------------------------------
# Sentence embeddings
# ---------------------------------------------------------------------------

def encode_sent_emb(item2meta: dict, id2item: list, n_items: int, config: dict,
                    raw_path: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    if os.path.exists(raw_path):
        logger.info(f'Loading cached raw embeddings from {raw_path}')
        return np.fromfile(raw_path, dtype=np.float32).reshape(-1, config['sent_emb_dim'])

    logger.info(f'Encoding {n_items - 1} sentences with {config["sent_emb_model"]} …')
    sentences = [item2meta[id2item[i]] for i in range(1, n_items)]

    device = config.get('device', 'cpu')
    model  = SentenceTransformer(config['sent_emb_model'], trust_remote_code=True).to(device)
    embs   = model.encode(sentences, convert_to_numpy=True,
                          batch_size=config.get('sent_emb_batch_size', 256),
                          show_progress_bar=True, device=device,
                          normalize_embeddings=True)
    embs = embs.astype(np.float32)
    embs.tofile(raw_path)
    return embs


def apply_pca(raw_embs: np.ndarray, train_mask: np.ndarray, config: dict,
              pca_path: str) -> np.ndarray:
    from sklearn.decomposition import PCA

    if os.path.exists(pca_path):
        logger.info(f'Loading cached PCA embeddings from {pca_path}')
        return np.fromfile(pca_path, dtype=np.float32).reshape(-1, config['sent_emb_pca'])

    logger.info(f'Applying PCA {raw_embs.shape[1]} → {config["sent_emb_pca"]} …')
    pca = PCA(n_components=config['sent_emb_pca'], whiten=config.get('pca_whiten', True))
    pca.fit(raw_embs[train_mask])
    embs = pca.transform(raw_embs).astype(np.float32)
    if config.get('normalize_after_pca', True):
        embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12
    embs.tofile(pca_path)
    return embs


def get_train_mask(all_item_seqs: dict, item2id: dict, n_items: int) -> np.ndarray:
    """Boolean mask: True = item appears in at least one training history."""
    # training items = items that appear as labels in leave-one-out training split
    # (i.e., in any seq of length ≥ 3, the third-to-last item and earlier)
    # Mirror AmazonReviews2014._get_items_for_training: items reachable from train split
    train_items = set()
    for seq in all_item_seqs.values():
        if len(seq) > 2:
            for item in seq[:-2]:  # train history items
                train_items.add(item)
            train_items.add(seq[-3] if len(seq) >= 3 else seq[-2])   # train label
    mask = np.zeros(n_items - 1, dtype=bool)
    for item in train_items:
        iid = item2id.get(item, 0)
        if 1 <= iid < n_items:
            mask[iid - 1] = True
    logger.info(f'Train mask: {mask.sum()}/{n_items - 1} items in training set')
    return mask


# ---------------------------------------------------------------------------
# Semantic-ID quantization: OPQ baseline and SLPQ
# ---------------------------------------------------------------------------

def generate_sem_ids_opq(sent_embs: np.ndarray, train_mask: np.ndarray,
                          n_digit: int, codebook_size: int, disable_opq: bool,
                          id2item: list, config: dict) -> dict:
    import faiss

    n_bits = int(math.log2(codebook_size))
    if disable_opq:
        index_factory_str = f'IVF1,PQ{n_digit}x{n_bits}'
    else:
        index_factory_str = f'OPQ{n_digit},IVF1,PQ{n_digit}x{n_bits}'

    logger.info(f'FAISS index factory: {index_factory_str}')
    faiss.omp_set_num_threads(config.get('faiss_omp_num_threads', 8))

    use_gpu = config.get('opq_use_gpu', False)
    if use_gpu:
        res = faiss.StandardGpuResources()
        res.setTempMemory(1024 * 1024 * 512)
        co  = faiss.GpuClonerOptions()
        co.useFloat16 = n_digit >= 56

    index = faiss.index_factory(sent_embs.shape[1], index_factory_str,
                                 faiss.METRIC_INNER_PRODUCT)
    if use_gpu:
        index = faiss.index_cpu_to_gpu(res, config.get('opq_gpu_id', 0), index, co)

    logger.info('Training FAISS index …')
    index.train(sent_embs[train_mask])
    index.add(sent_embs)

    if use_gpu:
        index = faiss.index_gpu_to_cpu(index)

    # Extract PQ codes
    if isinstance(index, faiss.IndexPreTransform):
        ivf_index = faiss.downcast_index(index.index)
    else:
        ivf_index = faiss.downcast_index(index)

    invlists  = faiss.extract_index_ivf(ivf_index).invlists
    ls        = invlists.list_size(0)
    codes_ptr = invlists.get_codes(0)
    ids_ptr   = invlists.get_ids(0)
    codes_u8  = faiss.rev_swig_ptr(codes_ptr, ls * invlists.code_size)
    ids       = faiss.rev_swig_ptr(ids_ptr, ls).copy()
    codes_u8  = codes_u8.reshape(-1, invlists.code_size)

    item2sem_ids = {}
    for u8code, iid0 in zip(codes_u8, ids):
        bs   = faiss.BitstringReader(faiss.swig_ptr(u8code), invlists.code_size)
        code = [bs.read(n_bits) for _ in range(n_digit)]
        item = id2item[int(iid0) + 1]
        item2sem_ids[item] = tuple(int(v) for v in code)

    return item2sem_ids



def _spectral_groups(x_train: np.ndarray, n_digit: int) -> list:
    """
    Greedily partition PCA dimensions into n_digit groups with balanced
    spectral load, measured as the summed training-set variance.
    """
    # PCA-coordinate variances define the spectral load used by SLPQ.
    var = x_train.var(axis=0)
    order = np.argsort(-var)

    groups = [[] for _ in range(n_digit)]
    loads = np.zeros(n_digit, dtype=np.float64)

    # Assign each coordinate to the currently least-loaded SID position.
    for dim in order:
        g = int(np.argmin(loads))
        groups[g].append(int(dim))
        loads[g] += float(var[dim])

    groups = [np.array(sorted(g), dtype=np.int64) for g in groups]

    logger.info('SLPQ spectral loads:')
    for k, g in enumerate(groups):
        logger.info(
            f'  digit {k}: dims={len(g)}  '
            f'variance={var[g].sum():.6f}'
        )

    return groups


def generate_sem_ids_slpq(sent_embs: np.ndarray, train_mask: np.ndarray,
                          n_digit: int, codebook_size: int,
                          id2item: list, config: dict) -> dict:
    """
    Generate SLPQ semantic IDs.

    PCA coordinates are grouped by balanced spectral load, then each group is
    quantized independently with a position-specific k-means codebook.
    """
    import faiss

    faiss.omp_set_num_threads(config.get('faiss_omp_num_threads', 8))

    x = sent_embs.astype(np.float32)
    x_train = x[train_mask].astype(np.float32)

    # Build disjoint, load-balanced coordinate groups for SID positions.
    groups = _spectral_groups(x_train, n_digit)

    all_codes = np.zeros((x.shape[0], n_digit), dtype=np.int64)

    # Train one independent codebook for each SID position.
    for d, dims in enumerate(groups):
        xg_train = np.ascontiguousarray(x_train[:, dims])
        xg_all = np.ascontiguousarray(x[:, dims])

        logger.info(
            f'SLPQ digit {d}: training kmeans on shape {xg_train.shape}'
        )

        kmeans = faiss.Kmeans(
            d=xg_train.shape[1],
            k=codebook_size,
            niter=config.get('slpq_niter', 50),
            nredo=config.get('slpq_nredo', 3),
            verbose=False,
            spherical=config.get('slpq_spherical', False),
            seed=config.get('slpq_seed', 2026),
        )

        kmeans.train(xg_train)

        # Assign every item to its nearest centroid in this position.
        _, codes = kmeans.index.search(xg_all, 1)
        all_codes[:, d] = codes[:, 0].astype(np.int64)

    item2sem_ids = {}
    for iid0, code in enumerate(all_codes):
        item = id2item[iid0 + 1]
        item2sem_ids[item] = tuple(int(v) for v in code)

    return item2sem_ids

# ---------------------------------------------------------------------------
# Token ID mapping
# ---------------------------------------------------------------------------

SID_OFFSET = 3


def sem_ids_to_tokens(item2sem_ids: dict, n_digit: int, codebook_size: int) -> dict:
    """Convert raw codebook IDs to per-digit offset token IDs."""
    return {
        item: tuple(cb + SID_OFFSET + d * codebook_size
                    for d, cb in enumerate(cbs))
        for item, cbs in item2sem_ids.items()
    }


def build_mappings(item2tokens: dict, item2id: dict, id2item: list,
                   n_digit: int, n_items: int) -> tuple:
    item_id2tokens = np.zeros((n_items, n_digit), dtype=np.int64)
    tokens2item    = {}
    for item, toks in item2tokens.items():
        iid = item2id.get(item, 0)
        if iid > 0:
            item_id2tokens[iid] = np.array(toks, dtype=np.int64)
            tokens2item[tuple(toks)] = iid
    return item_id2tokens, tokens2item


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

AVAILABLE_CATEGORIES = [
    'Beauty', 'Books', 'Electronics', 'Movies_and_TV', 'CDs_and_Vinyl',
    'Clothing_Shoes_and_Jewelry', 'Home_and_Kitchen', 'Kindle_Store',
    'Sports_and_Outdoors', 'Cell_Phones_and_Accessories',
    'Health_and_Personal_Care', 'Toys_and_Games', 'Video_Games',
    'Tools_and_Home_Improvement', 'Apps_for_Android', 'Office_Products',
    'Pet_Supplies', 'Automotive', 'Grocery_and_Gourmet_Food',
    'Patio_Lawn_and_Garden', 'Baby', 'Digital_Music',
    'Musical_Instruments', 'Amazon_Instant_Video',
]


def parse_args():
    p = argparse.ArgumentParser(description='SLPQ/OPQ tokenization for SCOPE-GR')
    p.add_argument('--category',            type=str, required=True,
                   choices=AVAILABLE_CATEGORIES)
    p.add_argument('--output_dir',          type=str, required=True)
    p.add_argument('--data_dir',            type=str, default='data',
                   help='Directory for raw/processed data cache')
    # SID dimensions
    p.add_argument('--n_digit',             type=int, default=4)
    p.add_argument('--codebook_size',       type=int, default=256)
    # Sentence embeddings
    p.add_argument('--sent_emb_model',      type=str,
                   default='sentence-transformers/sentence-t5-base')
    p.add_argument('--sent_emb_dim',        type=int, default=768)
    p.add_argument('--sent_emb_pca',        type=int, default=256)
    p.add_argument('--sent_emb_batch_size', type=int, default=256)
    p.add_argument('--normalize_after_pca', type=lambda x: x.lower() == 'true',
                   default=True)
    # OPQ
    p.add_argument('--disable_opq',         type=lambda x: x.lower() == 'true',
                   default=False)
    p.add_argument('--force_regenerate_opq',type=lambda x: x.lower() == 'true',
                   default=False)
    p.add_argument('--opq_use_gpu',         type=lambda x: x.lower() == 'true',
                   default=False)
    p.add_argument('--opq_gpu_id',          type=int, default=0)
    p.add_argument('--faiss_omp_num_threads', type=int, default=8)
    # Misc
    p.add_argument('--device',              type=str, default='auto')
    p.add_argument('--dry_run',             type=lambda x: x.lower() == 'true',
                   default=False)
    
    p.add_argument('--tokenizer_method', type=str, default='opq',
               choices=['opq', 'slpq'])

    p.add_argument('--pca_whiten', type=lambda x: x.lower() == 'true',
                default=True)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    if args.dry_run:
        n_bits = int(math.log2(args.codebook_size))
        pfx = 'OPQ' if not args.disable_opq else 'IVF1'
        quant = (f'OPQ{args.n_digit},IVF1,PQ{args.n_digit}x{n_bits}'
                 if not args.disable_opq
                 else f'IVF1,PQ{args.n_digit}x{n_bits}')
        model_base = os.path.basename(args.sent_emb_model)
        tag = (f'{model_base}_pca{args.sent_emb_pca}_{quant}'
               f'_{args.n_digit}d')
        print('[DRY RUN] tokenize.py — would produce:')
        print(f'  category    : {args.category}')
        print(f'  output_dir  : {args.output_dir}')
        print(f'  SID shape   : {args.n_digit} digits × codebook {args.codebook_size}')
        print(f'  quant tag   : {quant}')
        print(f'  artifacts   :')
        for fname in [
            'all_item_seqs.json', 'id_mapping.json', 'metadata.sentence.json',
            f'{model_base}_raw_d{args.sent_emb_dim}.sent_emb',
            f'{model_base}_pca{args.sent_emb_pca}.sent_emb',
            f'{model_base}_pca{args.sent_emb_pca}_{quant}.sem_ids',
            f'item_id2tokens_{tag}.npy',
            f'tokens2item_{tag}.pkl',
            'manifest.json',
        ]:
            print(f'    {args.output_dir}/{fname}')
        print('[DRY RUN] Exiting without computation.')
        return

    # ------------------------------------------------------------------ logging
    os.makedirs(args.output_dir, exist_ok=True)
    log_file = os.path.join(args.output_dir, 'tokenize.log')
    setup_logger(log_file)
    logger.info('=' * 60)
    logger.info('SCOPE-GR SLPQ Tokenization')
    logger.info('=' * 60)
    logger.info(f'Category     : {args.category}')
    logger.info(f'Output dir   : {args.output_dir}')
    logger.info(f'n_digit      : {args.n_digit}   codebook_size: {args.codebook_size}')
    logger.info(f'Sent emb     : {args.sent_emb_model}  dim={args.sent_emb_dim}  pca={args.sent_emb_pca}')
    logger.info(f'Tokenizer    : {args.tokenizer_method.upper()}')
    logger.info(f'Force regen  : {args.force_regenerate_opq}')


    # ------------------------------------------------------------------ setup
    device = args.device
    if device == 'auto':
        try:
            import torch
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        except ImportError:
            device = 'cpu'
    logger.info(f'Device       : {device}')

    n_bits     = int(math.log2(args.codebook_size))
    model_base = os.path.basename(args.sent_emb_model)


    pca_tag = (
        f'pca{args.sent_emb_pca}'
        f'_w{int(args.pca_whiten)}'
        f'_n{int(args.normalize_after_pca)}'
    )
    

    if args.tokenizer_method == 'opq':
        quant_tag = (f'OPQ{args.n_digit},IVF1,PQ{args.n_digit}x{n_bits}'
                    if not args.disable_opq
                    else f'IVF1,PQ{args.n_digit}x{n_bits}')
    else:
        quant_tag = f'SLPQ{args.n_digit}x{n_bits}'

    map_tag = f'{model_base}_{pca_tag}_{quant_tag}_{args.n_digit}d'

    cache_dir     = os.path.join(args.data_dir, 'AmazonReviews2014', args.category)
    raw_dir       = os.path.join(cache_dir, 'raw')
    processed_dir = os.path.join(cache_dir, 'processed')
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    logger.info(f'Cache dir    : {cache_dir}')

    # ------------------------------------------------------------------ download
    base_url = 'https://snap.stanford.edu/data/amazon/productGraph/categoryFiles'
    reviews_url = f'{base_url}/reviews_{args.category}_5.json.gz'
    meta_url    = f'{base_url}/meta_{args.category}.json.gz'

    reviews_gz = os.path.join(raw_dir, os.path.basename(reviews_url))
    meta_gz    = os.path.join(raw_dir, os.path.basename(meta_url))

    _download_if_needed(reviews_url, reviews_gz)
    _download_if_needed(meta_url, meta_gz)

    # ------------------------------------------------------------------ reviews
    logger.info('─' * 40)
    logger.info('STAGE 1/5  Reviews')
    all_item_seqs, id_mapping = process_reviews(reviews_gz, processed_dir)
    n_items = len(id_mapping['id2item'])
    item2id = id_mapping['item2id']
    id2item = id_mapping['id2item']
    logger.info(f'{n_items - 1} items  |  {len(all_item_seqs)} users')

    # ------------------------------------------------------------------ metadata
    logger.info('─' * 40)
    logger.info('STAGE 2/5  Metadata')
    item2meta = process_metadata(meta_gz, item2id, processed_dir)

    # ------------------------------------------------------------------ embeddings
    config = {
        'sent_emb_model':      args.sent_emb_model,
        'sent_emb_dim':        args.sent_emb_dim,
        'sent_emb_pca':        args.sent_emb_pca,
        'sent_emb_batch_size': args.sent_emb_batch_size,
        'normalize_after_pca': args.normalize_after_pca,
        'opq_use_gpu':         args.opq_use_gpu,
        'opq_gpu_id':          args.opq_gpu_id,
        'faiss_omp_num_threads': args.faiss_omp_num_threads,
        'device':              device,
        'pca_whiten': args.pca_whiten,
        'slpq_niter': 50,
        'slpq_nredo': 3,
        'slpq_spherical': False,
        'slpq_seed': 2026,
    }

    raw_path = os.path.join(processed_dir,
                            f'{model_base}_raw_d{args.sent_emb_dim}.sent_emb')
    pca_path = os.path.join(processed_dir,
                            f'{model_base}_{pca_tag}.sent_emb')

    logger.info('─' * 40)
    logger.info('STAGE 3/5  Sentence Embeddings')
    raw_embs = encode_sent_emb(item2meta, id2item, n_items, config, raw_path)
    logger.info(f'Raw embeddings shape: {raw_embs.shape}')

    if args.sent_emb_pca > 0:
        train_mask_pca = get_train_mask(all_item_seqs, item2id, n_items)
        sent_embs = apply_pca(raw_embs, train_mask_pca, config, pca_path)
    else:
        sent_embs = raw_embs
    logger.info(f'Final embeddings shape: {sent_embs.shape}')

    # ------------------------------------------------------------------ sem IDs
    logger.info('─' * 40)
    logger.info('STAGE 4/5  Semantic-ID Quantization')
    sem_ids_path = os.path.join(processed_dir,f'{model_base}_{pca_tag}_{quant_tag}.sem_ids')
    if args.force_regenerate_opq or not os.path.exists(sem_ids_path):
        train_mask_opq = get_train_mask(all_item_seqs, item2id, n_items)

        if args.tokenizer_method == 'opq':
            item2sem_ids = generate_sem_ids_opq(
                sent_embs, train_mask_opq,
                args.n_digit, args.codebook_size,
                args.disable_opq, id2item, config,
            )
        else:
            item2sem_ids = generate_sem_ids_slpq(
                sent_embs, train_mask_opq,
                args.n_digit, args.codebook_size,
                id2item, config,
            )
        with open(sem_ids_path, 'w') as f:
            json.dump(item2sem_ids, f)
        logger.info(f'Saved sem_ids → {sem_ids_path}')
    else:
        logger.info(f'Loading existing sem_ids from {sem_ids_path}')
        with open(sem_ids_path) as f:
            item2sem_ids = json.load(f)
    logger.info(f'Semantic IDs assigned to {len(item2sem_ids)} items')

    # ------------------------------------------------------------------ token mapping
    logger.info('─' * 40)
    logger.info('STAGE 5/5  Token Mappings')
    item2tokens    = sem_ids_to_tokens(item2sem_ids, args.n_digit, args.codebook_size)
    item_id2tokens, tokens2item = build_mappings(
        item2tokens, item2id, id2item, args.n_digit, n_items)

    fwd_path = os.path.join(processed_dir, f'item_id2tokens_{map_tag}.npy')
    inv_path = os.path.join(processed_dir, f'tokens2item_{map_tag}.pkl')
    if args.force_regenerate_opq or not os.path.exists(fwd_path):
        np.save(fwd_path, item_id2tokens)
        with open(inv_path, 'wb') as f:
            pickle.dump(tokens2item, f)
        logger.info(f'Saved item_id2tokens → {fwd_path}')
        logger.info(f'Saved tokens2item    → {inv_path}')

    # ------------------------------------------------------------------ copy to output_dir
    import shutil
    artifacts = [
        ('all_item_seqs.json',          os.path.join(processed_dir, 'all_item_seqs.json')),
        ('id_mapping.json',             os.path.join(processed_dir, 'id_mapping.json')),
        ('metadata.sentence.json',      os.path.join(processed_dir, 'metadata.sentence.json')),
        (os.path.basename(raw_path),    raw_path),
        (os.path.basename(pca_path),    pca_path),
        (os.path.basename(sem_ids_path), sem_ids_path),
        (os.path.basename(fwd_path),    fwd_path),
        (os.path.basename(inv_path),    inv_path),
    ]
    for fname, src in artifacts:
        dst = os.path.join(args.output_dir, fname)
        if src != dst and os.path.exists(src):
            shutil.copy2(src, dst)

    # ------------------------------------------------------------------ manifest
    manifest = {
        'category':    args.category,
        'n_digit':     args.n_digit,
        'codebook_size': args.codebook_size,
        'n_items':     n_items,
        'sent_emb_model': args.sent_emb_model,
        'sent_emb_dim': args.sent_emb_dim,
        'sent_emb_pca': args.sent_emb_pca,
        'quant_tag':   quant_tag,
        'map_tag':     map_tag,
        'fwd_file':    os.path.basename(fwd_path),
        'inv_file':    os.path.basename(inv_path),
        'sem_ids_file': os.path.basename(sem_ids_path),
        'raw_emb_file': os.path.basename(raw_path),
        'pca_emb_file': os.path.basename(pca_path),
        'vocab_size':  3 + args.n_digit * args.codebook_size,
    }
    manifest_path = os.path.join(args.output_dir, 'manifest.json')
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    logger.info('─' * 40)
    logger.info('TOKENIZATION COMPLETE')
    logger.info(f'  items     : {n_items - 1}')
    logger.info(f'  n_digit   : {args.n_digit}   codebook_size: {args.codebook_size}')
    logger.info(f'  vocab_size: {manifest["vocab_size"]}')
    logger.info(f'  artifacts : {args.output_dir}')
    logger.info(f'  log saved : {log_file}')
    logger.info('=' * 60)


if __name__ == '__main__':
    main()