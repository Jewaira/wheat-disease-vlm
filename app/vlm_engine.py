"""
VLM Engine — Qwen 2.5-VL + LoRA Inference Engine.

Supports two inference modes:
  1. LOCAL:  Loads Qwen 2.5-VL base model + LoRA adapter directly
             using HuggingFace Transformers + PEFT with 4-bit quantization.
  2. COLAB:  Sends images to a remote Colab-hosted model via HTTP/Ngrok.

The engine uses the exact same system prompt that was used during
fine-tuning to ensure consistency between training and inference.
"""

import base64
import io
import logging
from pathlib import Path
from typing import Optional, Union

import requests

from config import (
    INFERENCE_MODE,
    BASE_MODEL_ID,
    ADAPTER_PATH,
    USE_4BIT,
    COLAB_API_URL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    GENERATION_CONFIG,
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
)

logger = logging.getLogger(__name__)


class VLMEngine:
    """
    Vision Language Model engine for wheat disease diagnosis.

    Supports local inference (Transformers + PEFT + LoRA) and remote
    inference (Colab via Ngrok). The inference mode is determined by
    the INFERENCE_MODE config parameter.

    Local mode loads the model lazily on first inference call to
    avoid blocking the FastAPI startup.
    """

    def __init__(self, mode: str = INFERENCE_MODE):
        self.mode = mode
        self._model = None
        self._processor = None
        self._device = None
        logger.info("VLMEngine initialized in '%s' mode", self.mode)

    # -------------------------------------------------------------------------
    # Lazy Model Loading (Local Mode)
    # -------------------------------------------------------------------------

    def _load_local_model(self):
        """Load Qwen 2.5-VL + LoRA adapter with 4-bit quantization."""
        if self._model is not None:
            return  # Already loaded

        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        logger.info("Loading base model: %s", BASE_MODEL_ID)

        init_kwargs = {
            "device_map": "auto",
            "torch_dtype": torch.float16,
        }

        # Apply 4-bit quantization if enabled
        if USE_4BIT:
            try:
                from transformers import BitsAndBytesConfig
                init_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    llm_int8_enable_fp32_cpu_offload=True,
                )
                logger.info("4-bit quantization enabled via BitsAndBytes")
            except ImportError:
                logger.warning(
                    "bitsandbytes not installed. Loading model without quantization. "
                    "Install with: pip install bitsandbytes"
                )

        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            BASE_MODEL_ID, **init_kwargs
        )

        # Load LoRA adapter if available
        adapter_path = Path(ADAPTER_PATH)
        if adapter_path.exists() and (adapter_path / "adapter_config.json").exists():
            from peft import PeftModel
            logger.info("Loading LoRA adapter from: %s", adapter_path)
            self._model = PeftModel.from_pretrained(base_model, str(adapter_path))
            logger.info("✅ LoRA adapter loaded successfully")
        else:
            logger.warning(
                "No LoRA adapter found at '%s'. Using base model only. "
                "Download the adapter from Google Drive and extract to this path.",
                adapter_path,
            )
            self._model = base_model

        self._processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)
        self._device = next(self._model.parameters()).device
        logger.info("Model loaded on device: %s", self._device)

    # -------------------------------------------------------------------------
    # Health & Status
    # -------------------------------------------------------------------------

    def check_connection(self) -> bool:
        """Check if the inference backend is reachable."""
        if self.mode == "local":
            # For local mode, check if adapter exists
            adapter_path = Path(ADAPTER_PATH)
            return adapter_path.exists() or True  # Base model always works
        elif self.mode == "colab":
            try:
                resp = requests.get(
                    f"{COLAB_API_URL}/health",
                    timeout=5,
                    headers={"ngrok-skip-browser-warning": "true"},
                )
                return resp.status_code == 200
            except requests.ConnectionError:
                logger.error("Cannot connect to Colab at %s", COLAB_API_URL)
                return False
        else:
            # Legacy Ollama mode
            try:
                resp = requests.get(
                    f"{OLLAMA_BASE_URL}/api/tags",
                    timeout=5,
                    headers={"ngrok-skip-browser-warning": "true"},
                )
                return resp.status_code == 200
            except requests.ConnectionError:
                return False

    def check_model_available(self) -> bool:
        """Check if the model/adapter is available."""
        if self.mode == "local":
            adapter_path = Path(ADAPTER_PATH)
            has_adapter = (adapter_path / "adapter_config.json").exists()
            if has_adapter:
                logger.info("LoRA adapter found at %s", adapter_path)
            else:
                logger.warning("No adapter found. Will use base model.")
            return True  # Base model is always downloadable
        elif self.mode == "colab":
            return self.check_connection()
        else:
            # Legacy Ollama mode
            try:
                resp = requests.get(
                    f"{OLLAMA_BASE_URL}/api/tags",
                    timeout=5,
                    headers={"ngrok-skip-browser-warning": "true"},
                )
                if resp.status_code == 200:
                    models = resp.json().get("models", [])
                    model_names = [m.get("name", "") for m in models]
                    return any(
                        OLLAMA_MODEL in name
                        or name.startswith(OLLAMA_MODEL.split(":")[0])
                        for name in model_names
                    )
                return False
            except requests.ConnectionError:
                return False

    # -------------------------------------------------------------------------
    # Image Encoding
    # -------------------------------------------------------------------------

    @staticmethod
    def encode_image_to_base64(image_source: Union[str, Path, bytes]) -> str:
        """
        Encode an image to base64 string.

        Args:
            image_source: File path (str/Path) or raw bytes of the image.

        Returns:
            Base64-encoded string of the image.

        Raises:
            FileNotFoundError: If the image path does not exist.
            ValueError: If the image source type is unsupported.
        """
        if isinstance(image_source, (str, Path)):
            path = Path(image_source)
            if not path.exists():
                raise FileNotFoundError(f"Image not found: {path}")
            with open(path, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        elif isinstance(image_source, bytes):
            return base64.b64encode(image_source).decode("utf-8")
        else:
            raise ValueError(f"Unsupported image source type: {type(image_source)}")

    # -------------------------------------------------------------------------
    # Local Inference
    # -------------------------------------------------------------------------

    def _diagnose_local(
        self,
        image_source: Union[str, Path, bytes],
        user_question: str,
        temperature: Optional[float] = None,
    ) -> str:
        """Run inference locally using Transformers + PEFT."""
        import torch
        from qwen_vl_utils import process_vision_info

        self._load_local_model()

        # Prepare image for the processor
        if isinstance(image_source, bytes):
            from PIL import Image
            pil_image = Image.open(io.BytesIO(image_source)).convert("RGB")
        elif isinstance(image_source, (str, Path)):
            from PIL import Image
            pil_image = Image.open(str(image_source)).convert("RGB")
        else:
            raise ValueError(f"Unsupported image source: {type(image_source)}")

        # Build messages in Qwen2.5-VL format (matching training exactly)
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image, "max_pixels": 262144},  # = image_max_pixels in training
                    {"type": "text", "text": USER_PROMPT_TEMPLATE},
                ],
            },
        ]

        # Tokenize
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self._device)

        # Generate
        temp = temperature or GENERATION_CONFIG["temperature"]
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=GENERATION_CONFIG["max_tokens"],
                temperature=temp,
                top_p=GENERATION_CONFIG["top_p"],
                do_sample=temp > 0,
            )

        # Decode only the new tokens (skip the input)
        response = self._processor.batch_decode(
            output_ids[:, inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        )[0]

        return response.strip()

    # -------------------------------------------------------------------------
    # Remote/Colab Inference
    # -------------------------------------------------------------------------

    def _diagnose_colab(
        self,
        image_source: Union[str, Path, bytes],
        user_question: str,
        temperature: Optional[float] = None,
    ) -> str:
        """Send image to remote Colab server for inference."""
        image_b64 = self.encode_image_to_base64(image_source)

        payload = {
            "image_base64": image_b64,
            "question": user_question,
            "temperature": temperature or GENERATION_CONFIG["temperature"],
        }

        try:
            resp = requests.post(
                f"{COLAB_API_URL}/diagnose",
                json=payload,
                timeout=300,
                headers={"ngrok-skip-browser-warning": "true"},
            )
        except requests.ConnectionError as e:
            raise ConnectionError(
                f"Cannot connect to Colab at {COLAB_API_URL}. "
                f"Is the Colab notebook running?"
            ) from e

        if resp.status_code != 200:
            raise RuntimeError(
                f"Colab API error (HTTP {resp.status_code}): {resp.text}"
            )

        result = resp.json()
        return result.get("response", result.get("text", ""))

    # -------------------------------------------------------------------------
    # Legacy Ollama Inference
    # -------------------------------------------------------------------------

    def _diagnose_ollama(
        self,
        image_source: Union[str, Path, bytes],
        user_question: str,
        temperature: Optional[float] = None,
    ) -> str:
        """Run inference via Ollama API (legacy mode)."""
        from prompt_builder import build_system_prompt, build_diagnostic_prompt

        image_b64 = self.encode_image_to_base64(image_source)
        diagnostic_prompt = build_diagnostic_prompt(user_question)

        payload = {
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": build_system_prompt()},
                {"role": "user", "content": diagnostic_prompt, "images": [image_b64]},
            ],
            "stream": False,
            "options": {
                "temperature": temperature or GENERATION_CONFIG["temperature"],
                "top_p": GENERATION_CONFIG["top_p"],
                "num_predict": GENERATION_CONFIG["max_tokens"],
                "seed": GENERATION_CONFIG["seed"],
            },
        }

        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json=payload,
                timeout=300,
                headers={"ngrok-skip-browser-warning": "true"},
            )
        except requests.ConnectionError as e:
            raise ConnectionError(
                f"Cannot connect to Ollama at {OLLAMA_BASE_URL}."
            ) from e

        if resp.status_code != 200:
            raise RuntimeError(
                f"Ollama API error (HTTP {resp.status_code}): {resp.text}"
            )

        result = resp.json()
        return result.get("message", {}).get("content", "")

    # -------------------------------------------------------------------------
    # Main Inference Entry Point
    # -------------------------------------------------------------------------

    def diagnose(
        self,
        image_source: Union[str, Path, bytes],
        user_question: str,
        temperature: Optional[float] = None,
    ) -> str:
        """
        Run wheat disease diagnosis on a crop image.

        Routes to the appropriate backend based on INFERENCE_MODE:
          - 'local': Transformers + PEFT (LoRA) on local GPU
          - 'colab': Remote Colab via Ngrok
          - 'ollama': Legacy Ollama mode

        Args:
            image_source: Path to image file or raw image bytes.
            user_question: The farmer's question about their crop.
            temperature: Override default generation temperature.

        Returns:
            Raw text output from the VLM containing the 4-part response.
        """
        logger.info("Diagnosis request [mode=%s]", self.mode)

        if self.mode == "local":
            output = self._diagnose_local(image_source, user_question, temperature)
        elif self.mode == "colab":
            output = self._diagnose_colab(image_source, user_question, temperature)
        else:
            output = self._diagnose_ollama(image_source, user_question, temperature)

        if not output:
            raise RuntimeError("Model returned empty response.")

        logger.info("Diagnosis complete. Output length: %d chars", len(output))
        return output
