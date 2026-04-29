MODEL_NAME="Qwen/qwen3.5:35b-a3b"
TP_SIZE=2

PAPER_NAME="Policy-motor-learning"
PDF_PATH="./paper/2025.10.17.682587v1.full.pdf" # .pdf
PDF_JSON_PATH="../paper/2025.10.17.682587v1.full.json" # .json
PDF_JSON_CLEANED_PATH="../paper/2025.10.17.682587v1.full_cleaned.json" # _cleaned.json
OUTPUT_DIR="../outputs/Policy-motor-learning_dscoder"
OUTPUT_REPO_DIR="../outputs/Policy-motor-learning_dscoder_repo"

mkdir -p $OUTPUT_DIR
mkdir -p $OUTPUT_REPO_DIR

echo $PAPER_NAME

echo "------- Preprocess -------"

python ../codes/0_pdf_process.py \
    --input_json_path ${PDF_JSON_PATH} \
    --output_json_path ${PDF_JSON_CLEANED_PATH} \


echo "------- PaperCoder -------"

python ../codes/1_planning_llm.py \
    --paper_name $PAPER_NAME \
    --model_name ${MODEL_NAME} \
    --tp_size ${TP_SIZE} \
    --pdf_json_path ${PDF_JSON_CLEANED_PATH} \
    --output_dir ${OUTPUT_DIR}

python ../codes/1.1_extract_config.py \
    --paper_name $PAPER_NAME \
    --output_dir ${OUTPUT_DIR}

cp -rp ${OUTPUT_DIR}/planning_config.yaml ${OUTPUT_REPO_DIR}/config.yaml

python ../codes/2_analyzing_llm.py \
    --paper_name $PAPER_NAME \
    --model_name ${MODEL_NAME} \
    --tp_size ${TP_SIZE} \
    --pdf_json_path ${PDF_JSON_CLEANED_PATH} \
    --output_dir ${OUTPUT_DIR}

python ../codes/3_coding_llm.py  \
    --paper_name $PAPER_NAME \
    --model_name ${MODEL_NAME} \
    --tp_size ${TP_SIZE} \
    --pdf_json_path ${PDF_JSON_CLEANED_PATH} \
    --output_dir ${OUTPUT_DIR} \
    --output_repo_dir ${OUTPUT_REPO_DIR} \