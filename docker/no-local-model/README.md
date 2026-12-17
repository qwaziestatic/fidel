Empty on purpose: the default `hf_model` build context (see `docker-compose.yml`). With it, the
image build downloads the embedding model from the Hugging Face Hub. Set `HF_MODEL_DIR` to a
local Hugging Face cache folder of the model to copy it from there instead.
