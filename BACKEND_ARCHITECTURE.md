# Backend Architecture

This project currently exposes a Python inference pipeline. It is not yet an
HTTP backend, but its components can be used as the model layer for one.

## System overview

```text
Client or CLI
    |
    v
Image + text prompt
    |
    v
PaliGemmaProcessor
    |
    +-- Resize and normalize image
    +-- Tokenize prompt
    +-- Insert image-token placeholders
    |
    v
PaliGemmaForConditionalGeneration
    |
    +-- SigLIP vision encoder
    +-- Multimodal projector
    +-- Gemma language model
    |
    v
Autoregressive token generation
    |
    v
Generated text answer
```

## VLM, vision model, and LLM roles

The complete multimodal system is a **PaliGemma-style VLM**:

```text
PaliGemma VLM
├── SigLIP-style vision encoder
├── Multimodal projector
└── Gemma-style language model
```

- **VLM:** PaliGemma is the overall vision-language model. It accepts an image
  and a text prompt and produces text.
- **Vision model:** SigLIP converts the image into patch-level visual features.
- **LLM:** Gemma is the language decoder that processes the combined visual and
  text sequence and generates the answer.

The repository does not call a separate LLM service. The Gemma-style decoder
is part of the PaliGemma model implementation.

## Model and checkpoint

The Python classes implement the PaliGemma, SigLIP, and Gemma architecture.
The checkpoint supplied through `--model_path` provides the trained weights
and configuration.

The checkpoint directory is expected to contain:

- `config.json`
- tokenizer files
- `.safetensors` model weights

`config.json` defines the vision configuration, text configuration, image
size, patch size, hidden dimensions, attention dimensions, and vocabulary
size. `utils.py` reads that configuration and constructs the custom model.

The exact checkpoint determines the model variant. For example, a
`paligemma-3b-pt-224` checkpoint represents a PaliGemma 3B pretrained
224-pixel model. The code remains checkpoint-configurable and does not hardcode
one model variant.

## Request flow

### 1. Load model and tokenizer

`VLMInference` in `inference.py` calls `load_hf_model()`:

1. Load the tokenizer with `AutoTokenizer`.
2. Read `config.json`.
3. Build `PaliGemmaForConditionalGeneration`.
4. Load `.safetensors` weights.
5. Tie the language-model output weights to the token embeddings.

### 2. Prepare image and prompt

`PaliGemmaProcessor`:

1. Resizes the image to the configured image size.
2. Converts pixels to normalized channel-first tensors.
3. Repeats `<image>` tokens for every image patch.
4. Adds the BOS token and text prompt.
5. Tokenizes the sequence.

For a 224×224 image and 16×16 patches, the image has 14×14 = 196 patches.
The processor therefore inserts 196 image-token positions.

### 3. Encode the image

`SiglipVisionModel`:

1. Splits the image into patches.
2. Converts patches to embeddings.
3. Adds positional embeddings.
4. Processes patch embeddings through SigLIP transformer layers.
5. Produces one visual feature vector per patch.

### 4. Project visual features

`PaliGemmaMultiModelProjector` converts the SigLIP feature dimension to the
Gemma hidden dimension. The projected features can then be placed in the
language-model embedding sequence.

### 5. Fuse image and text

`PaliGemmaForConditionalGeneration`:

1. Converts text token IDs to Gemma token embeddings.
2. Replaces `<image>` positions with projected visual features.
3. Creates the causal attention mask and position IDs.
4. Passes the combined sequence to Gemma.

The resulting sequence has this shape:

```text
[visual tokens] + [BOS] + [text prompt tokens]
```

### 6. Generate the answer

`GemmaForCausalLM` produces logits for the next token. `VLMInference.generate()` then:

1. Uses greedy decoding or top-p sampling.
2. Appends the selected token.
3. Reuses previous keys and values through `KVCache`.
4. Continues until EOS or the configured token limit.
5. Decodes generated token IDs into text.

## Current boundary

The current entry point is a CLI:

```text
Python CLI
    -> load model
    -> process image and prompt
    -> generate text
    -> print answer
```

The model is loaded once by `VLMInference` and inference is synchronous.
The same object can be reused for multiple requests.

## Future HTTP backend boundary

The next backend can place an API layer around the existing model pipeline:

```text
Web or mobile client
    |
    v
HTTP API
    |
    v
Validate image and prompt
    |
    v
PaliGemmaProcessor
    |
    v
PaliGemmaForConditionalGeneration
    |
    v
JSON response
```

The API should load the model at startup, accept one image and one prompt per
request, and return the generated answer as JSON. The model and processor
should be shared between requests so that weights are not loaded for every
call.

## Example use case

For visual question answering:

```text
Image: warehouse shelf photo
Prompt: "Which item is out of stock?"
Answer: generated text describing the missing item
```

This is suitable for image inspection, document understanding, accessibility
descriptions, quality checks, and other image-plus-question workflows.
