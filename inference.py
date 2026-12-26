from PIL import Image
import fire
import torch

from model_gemma import KVCache
from processing_paligemma import PaliGemmaProcessor
from utils import load_hf_model


def resolve_device(only_cpu=False):
    if only_cpu:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _sample_top_p(probs, p):
    probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    mask = probs_sum - probs_sort > p
    probs_sort[mask] = 0.0
    probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))

    next_token = torch.multinomial(probs_sort, num_samples=1)
    return torch.gather(probs_idx, -1, next_token)


class VLMInference:
    def __init__(self, model_path, only_cpu=False):
        if not model_path:
            raise ValueError("model_path is required")

        self.device = resolve_device(only_cpu)
        model, tokenizer = load_hf_model(model_path, self.device)
        self.model = model.to(self.device).eval()

        num_image_tokens = self.model.config.vision_config.num_image_tokens
        image_size = self.model.config.vision_config.image_size
        self.processor = PaliGemmaProcessor(
            tokenizer,
            num_image_tokens,
            image_size,
        )

    def _prepare_model_inputs(self, prompt, image):
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image")

        model_inputs = self.processor(
            text=[prompt],
            images=[image.convert("RGB")],
        )
        return {
            key: value.to(self.device)
            for key, value in model_inputs.items()
        }

    def generate(
        self,
        prompt,
        image,
        max_tokens_to_generate=100,
        temperature=0.8,
        top_p=0.9,
        do_sample=False,
    ):
        if not prompt:
            raise ValueError("prompt is required")
        if max_tokens_to_generate <= 0:
            raise ValueError("max_tokens_to_generate must be greater than zero")
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be greater than zero and at most one")

        model_inputs = self._prepare_model_inputs(prompt, image)
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]
        pixel_values = model_inputs["pixel_values"]
        kv_cache = KVCache()
        stop_token = self.processor.tokenizer.eos_token_id
        generated_tokens = []

        with torch.inference_mode():
            for _ in range(max_tokens_to_generate):
                outputs = self.model(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    attention_mask=attention_mask,
                    kv_cache=kv_cache,
                )

                kv_cache = outputs["kv_cache"]
                next_token_logits = outputs["logits"][:, -1, :]

                if do_sample:
                    probabilities = torch.softmax(
                        next_token_logits / temperature,
                        dim=-1,
                    )
                    next_token = _sample_top_p(probabilities, top_p)
                else:
                    next_token = torch.argmax(
                        next_token_logits,
                        dim=-1,
                        keepdim=True,
                    )

                if next_token.size() != (1, 1):
                    raise RuntimeError(
                        f"Expected one next token, received shape {next_token.size()}"
                    )

                next_token = next_token.squeeze(0)
                generated_tokens.append(next_token)

                if next_token.item() == stop_token:
                    break

                input_ids = next_token.unsqueeze(-1)
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        torch.ones(
                            (1, 1),
                            dtype=attention_mask.dtype,
                            device=attention_mask.device,
                        ),
                    ],
                    dim=-1,
                )

        generated_tokens = torch.cat(generated_tokens, dim=-1)
        return self.processor.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        )

    def generate_from_path(
        self,
        prompt,
        image_file_path,
        max_tokens_to_generate=100,
        temperature=0.8,
        top_p=0.9,
        do_sample=False,
    ):
        with Image.open(image_file_path) as image:
            image.load()
            return self.generate(
                prompt,
                image.copy(),
                max_tokens_to_generate,
                temperature,
                top_p,
                do_sample,
            )


def main(
    model_path=None,
    prompt=None,
    image_file_path=None,
    max_tokens_to_generate=100,
    temperature=0.8,
    top_p=0.9,
    do_sample=False,
    only_cpu=False,
):
    inference = VLMInference(model_path, only_cpu)
    print(f"Device in use: {inference.device}")
    print("Running inference")

    answer = inference.generate_from_path(
        prompt,
        image_file_path,
        max_tokens_to_generate,
        temperature,
        top_p,
        do_sample,
    )
    print(prompt + answer)


if __name__ == "__main__":
    fire.Fire(main)
