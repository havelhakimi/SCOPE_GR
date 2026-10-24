#!/usr/bin/env bash
# ============================================================
# run_sports.sh
# End-to-end SCOPE-GR pipeline for Amazon Sports and Outdoors:
# SLPQ tokenization, SVC training, and CGDD test inference.
# All output is mirrored to logs/pipeline_sports.log.
# ============================================================

set -euo pipefail

GPU=${GPU:-1}
ARTIFACT_DIR=${ARTIFACT_DIR:-artifacts_slpq/sports}
SAVE_DIR=${SAVE_DIR:-checkpoints}
RUN_NAME=${RUN_NAME:-sportsCATslpq_svc_p2lm010}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/sportsCATslpq_svc_p2lm010}
DATA_DIR=${DATA_DIR:-data}

mkdir -p "$ARTIFACT_DIR" "$SAVE_DIR/$RUN_NAME" "$OUTPUT_DIR" logs

LOG_FILE=${LOG_FILE:-logs/pipeline_sports.log}
exec > >(tee -a "$LOG_FILE") 2>&1

echo "============================================================"
echo "SCOPE-GR Sports and Outdoors Pipeline"
echo "Started : $(date '+%Y-%m-%d %H:%M:%S')"
echo "GPU     : $GPU"
echo "Log     : $LOG_FILE"
echo "============================================================"

# ---- [1/3] SLPQ tokenization ----
echo ""
echo ">>> [1/3] SLPQ Tokenization  $(date '+%H:%M:%S')"
CUDA_VISIBLE_DEVICES="$GPU" python tokenize_slpq.py \
  --category=Sports_and_Outdoors \
  --data_dir="$DATA_DIR" \
  --output_dir="$ARTIFACT_DIR" \
  --n_digit=4 \
  --codebook_size=256 \
  --sent_emb_model=sentence-transformers/sentence-t5-base \
  --sent_emb_dim=768 \
  --sent_emb_pca=256 \
  --sent_emb_batch_size=256 \
  --tokenizer_method=slpq \
  --pca_whiten=false \
  --normalize_after_pca=false \
  --force_regenerate_opq=false
echo "<<< SLPQ tokenization done  $(date '+%H:%M:%S')"

# ---- [2/3] SVC training ----
echo ""
echo ">>> [2/3] SVC Training  $(date '+%H:%M:%S')"
CUDA_VISIBLE_DEVICES="$GPU" python train_scope_gr.py \
  --artifact_dir="$ARTIFACT_DIR" \
  --save_dir="$SAVE_DIR" \
  --run_name="$RUN_NAME" \
  --n_digit=4 \
  --codebook_size=256 \
  --encoder_n_layer=1 \
  --decoder_n_layer=4 \
  --n_head=4 \
  --n_embd=256 \
  --n_inner=1024 \
  --share_decoder_output_embedding=true \
  --max_history_len=50 \
  --train_batch_size=1024 \
  --lr=0.003 \
  --warmup_steps=10000 \
  --weight_decay=0.0 \
  --dropout=0.1 \
  --grad_clip=1.0 \
  --label_smoothing=0.1 \
  --max_epochs=100 \
  --eval_start_epoch=20 \
  --patience=15 \
  --train_sliding=true \
  --min_hist_len=2 \
  --masking_strategy=svc \
  --svc_steps=auto \
  --svc_num_probes=2 \
  --svc_lambda=0.10 \
  --svc_conf_metric=msp \
  --beam_act=128 \
  --beam_max=128 \
  --top_k_final=10 \
  --mixed_precision=false
echo "<<< SVC training done  $(date '+%H:%M:%S')"

# ---- [3/3] CGDD test inference ----
echo ""
echo ">>> [3/3] CGDD Test Inference  $(date '+%H:%M:%S')"
CUDA_VISIBLE_DEVICES="$GPU" python infer.py \
  --checkpoint="$SAVE_DIR/$RUN_NAME/best_${RUN_NAME}.pt" \
  --config="$SAVE_DIR/$RUN_NAME/config.json" \
  --artifact_dir="$ARTIFACT_DIR" \
  --output_dir="$OUTPUT_DIR" \
  --beam_size=128 \
  --top_k_final=10 \
  --eval_batch_size=32 \
  --mode=catalog \
  --split=test
echo "<<< CGDD inference done  $(date '+%H:%M:%S')"

echo ""
echo "============================================================"
echo "PIPELINE COMPLETE  $(date '+%Y-%m-%d %H:%M:%S')"
echo "------------------------------------------------------------"
echo "Tokenizer log  : $ARTIFACT_DIR/tokenize.log"
echo "Training log   : $SAVE_DIR/$RUN_NAME/train.log"
echo "Inference log  : $OUTPUT_DIR/infer.log"
echo "Pipeline log   : $LOG_FILE"
echo "Metrics        : $OUTPUT_DIR/metrics.json"
echo "Predictions    : $OUTPUT_DIR/predictions.jsonl"
echo "============================================================"
