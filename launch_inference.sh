#!/bin/bash

MODEL_PATH="${1:-${MODEL_PATH:-}}"
IMAGE_FILE_PATH="${2:-${IMAGE_FILE_PATH:-}}"
PROMPT="${3:-${PROMPT:-Describe this image.}}"
MAX_TOKENS_TO_GENERATE=500
TEMPERATURE=0.8
TOP_P=0.90
DO_SAMPLE="False"
ONLY_CPU="True"

if [ -z "$MODEL_PATH" ] || [ -z "$IMAGE_FILE_PATH" ]; then
    echo "Usage: ./launch_inference.sh /path/to/model /path/to/image [prompt]"
    exit 1
fi

python inference.py \
    --model_path "$MODEL_PATH" \
    --prompt "$PROMPT" \
    --image_file_path "$IMAGE_FILE_PATH" \
    --max_tokens_to_generate $MAX_TOKENS_TO_GENERATE \
    --temperature $TEMPERATURE \
    --top_p $TOP_P \
    --do_sample $DO_SAMPLE \
    --only_cpu $ONLY_CPU
