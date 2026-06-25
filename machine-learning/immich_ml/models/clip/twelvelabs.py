from typing import Any

import httpx
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from tokenizers import Tokenizer

from immich_ml.config import clean_name, log, settings
from immich_ml.models.base import InferenceModel
from immich_ml.models.clip.textual import BaseCLIPTextualEncoder
from immich_ml.models.clip.visual import BaseCLIPVisualEncoder
from immich_ml.models.transforms import decode_pil, serialize_np_array
from immich_ml.schemas import ModelSession

# TwelveLabs Marengo is a hosted multimodal embedding model. Unlike the OpenCLIP/MCLIP
# encoders it is not an ONNX model downloaded from HuggingFace: text and images are sent
# to the Marengo embedding endpoint and the returned float vector is used directly. Both
# modalities share the same embedding space, so the visual and textual encoders below stay
# compatible with Immich's existing smart-search pipeline.
#
# The model name as configured in Immich is mapped to the Marengo model the API expects via
# the `engine` property; e.g. `twelvelabs/marengo3.0` (cleaned to `marengo30`) -> `marengo3.0`.
_ENGINE_BY_CLEANED_NAME = {
    "marengo30": "marengo3.0",
    "Marengo-retrieval-27": "Marengo-retrieval-2.7",
}


class _MarengoSession:
    """Minimal ``ModelSession``-shaped wrapper around the Marengo embedding endpoint.

    Holding the ``httpx.Client`` here (instead of in the encoder) means it is created in
    ``_load`` and reused across predictions, mirroring how the ONNX encoders keep a single
    session object alive.
    """

    def __init__(self, engine: str) -> None:
        if not settings.twelvelabs_api_key:
            raise ValueError(
                "A TwelveLabs API key is required to use Marengo models. "
                "Set the MACHINE_LEARNING_TWELVELABS_API_KEY environment variable."
            )
        self.engine = engine
        self.client = httpx.Client(
            base_url=settings.twelvelabs_base_url,
            headers={"x-api-key": settings.twelvelabs_api_key},
            timeout=httpx.Timeout(60.0),
        )

    def embed(self, data: dict[str, Any], files: dict[str, Any] | None = None) -> NDArray[np.float32]:
        response = self.client.post("/embed", data={"model_name": self.engine, **data}, files=files)
        response.raise_for_status()
        body = response.json()
        # Response is keyed by modality, e.g. {"text_embedding": {"segments": [{"float": [...]}]}}.
        embedding = body.get("text_embedding") or body.get("image_embedding") or {}
        segments = embedding.get("segments")
        if not segments:
            raise RuntimeError(f"Marengo returned no embedding: {embedding.get('error_message', body)}")
        return np.array(segments[0]["float"], dtype=np.float32)


class _MarengoMixin(InferenceModel):
    @property
    def engine(self) -> str:
        cleaned = clean_name(self.model_name)
        engine = _ENGINE_BY_CLEANED_NAME.get(cleaned)
        if engine is None:
            raise ValueError(f"Unknown TwelveLabs model '{self.model_name}'")
        return engine

    def download(self) -> None:
        # Nothing to download: Marengo is a hosted model.
        pass

    def _download(self) -> None:
        pass

    def _load(self) -> ModelSession:
        log.debug(f"Initializing TwelveLabs Marengo session for '{self.model_name}'")
        return _MarengoSession(self.engine)  # type: ignore[return-value]

    @property
    def cached(self) -> bool:
        return True


class TwelveLabsTextualEncoder(_MarengoMixin, BaseCLIPTextualEncoder):
    def _load(self) -> ModelSession:
        # Skip BaseCLIPTextualEncoder._load (tokenizer/config files) entirely.
        return _MarengoMixin._load(self)

    def _predict(self, inputs: str, language: str | None = None) -> str:
        res = self.session.embed({"text": inputs})  # type: ignore[attr-defined]
        return serialize_np_array(res)

    def _load_tokenizer(self) -> Tokenizer:
        raise NotImplementedError

    def tokenize(self, text: str, language: str | None = None) -> dict[str, NDArray[np.int32]]:
        raise NotImplementedError


class TwelveLabsVisualEncoder(_MarengoMixin, BaseCLIPVisualEncoder):
    def _predict(self, inputs: Image.Image | bytes) -> str:
        image = decode_pil(inputs)
        buffer = _encode_jpeg(image)
        res = self.session.embed(  # type: ignore[attr-defined]
            data={},
            files={"image_file": ("image.jpg", buffer, "image/jpeg")},
        )
        return serialize_np_array(res)

    def transform(self, image: Image.Image) -> dict[str, NDArray[np.float32]]:
        raise NotImplementedError


def _encode_jpeg(image: Image.Image) -> bytes:
    from io import BytesIO

    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()
