"""Circuit breaker and client factory for resilient Gemini LLM cascades."""

import asyncio
import time
from typing import Any, Final

from google import genai
from google.genai import types

# Motifs identifiant un dépassement de quota journalier irrécupérable à court terme
DAILY_QUOTA_PATTERNS: Final[tuple[str, ...]] = (
    "limit: 20",
    "requests per day",
    "per day",
    "generaterequestsperday",
    "free_tier_requests",
)

# Motifs identifiant un modèle inexistant ou déprécié dans le catalogue API
NOT_FOUND_PATTERNS: Final[tuple[str, ...]] = (
    "404",
    "not found",
    "not_found",
)

# Paramètres réglables : retries rapides, cooldown surcharge et timeout HTTP SDK
TRANSIENT_MAX_ATTEMPTS: Final[int] = 2
TRANSIENT_RETRY_BASE_SECONDS: Final[float] = 1.0
TRANSIENT_COOLDOWN_SECONDS: Final[float] = 180.0
GENAI_HTTP_TIMEOUT_MS: Final[int] = 60_000
TRANSIENT_ERROR_PATTERNS: Final[tuple[str, ...]] = (
    "500",
    "502",
    "503",
    "504",
    "429",
    "unavailable",
    "deadline_exceeded",
    "timed out",
    "timeout",
    "resource_exhausted",
)


def create_genai_client(
    api_key: str,
    timeout_ms: int = GENAI_HTTP_TIMEOUT_MS,
) -> genai.Client:
    """Build a GenAI client with explicit HTTP timeout and zero hidden SDK retries.

    Disabling internal SDK retries prevents silent 15-60s stalls on 429/503
    errors and hands full retry/fallback control to ModelCircuitBreaker.

    Args:
        api_key: Google AI Studio API key.
        timeout_ms: Per-request HTTP timeout in milliseconds.

    Returns:
        genai.Client: Configured Google GenAI client instance.
    """
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def is_transient_error(error: Exception) -> bool:
    """Check if an API exception represents a temporary overload or RPM spike.

    Args:
        error: Raised exception from the GenAI client.

    Returns:
        bool: True if transient and eligible for backoff retry.
    """
    err_str = str(error).lower()
    return any(pattern in err_str for pattern in TRANSIENT_ERROR_PATTERNS)


def get_retry_delay(
    attempt: int,
    base_delay: float = TRANSIENT_RETRY_BASE_SECONDS,
) -> float:
    """Compute progressive backoff delay in seconds before the next attempt.

    Args:
        attempt: Zero-based attempt index that just failed.
        base_delay: Initial wait duration in seconds.

    Returns:
        float: Wait duration before next retry.
    """
    return base_delay * (attempt + 1)


class ModelCircuitBreaker:
    """Tracks and blacklists exhausted, unsupported, or overloaded Gemini models."""

    def __init__(self) -> None:
        """Initialize the circuit breaker with empty quarantine and cooldown maps."""
        # Modèles ayant atteint leur quota journalier
        self._exhausted_models: set[str] = set()
        # Modèles non répertoriés dans l'API Google
        self._unsupported_models: set[str] = set()
        # Modèles temporairement mis en pause suite à des erreurs 503 répétées
        self._cooldown_until: dict[str, float] = {}

    def is_available(self, model: str) -> bool:
        """Check if a model is currently eligible for invocation.

        Args:
            model: Identifier of the Gemini model.

        Returns:
            bool: True if available, False if quarantined or on cooldown.
        """
        if model in self._exhausted_models or model in self._unsupported_models:
            return False

        expiry = self._cooldown_until.get(model)
        if expiry is not None:
            if time.monotonic() < expiry:
                return False
            # Expiration atteinte : réintégration automatique du modèle
            self._cooldown_until.pop(model, None)

        return True

    def filter_available_models(self, models: list[str]) -> list[str]:
        """Return only non-quarantined models preserving original priority.

        Args:
            models: Ordered candidate model cascade.

        Returns:
            list[str]: Filtered list of eligible models.
        """
        return [m for m in models if self.is_available(m)]

    def record_failure(self, model: str, error: Exception) -> bool:
        """Analyze an API error and quarantine the model if unrecoverable.

        Args:
            model: Model identifier that triggered the error.
            error: Raised exception from GenAI client.

        Returns:
            bool: True if model was quarantined (unrecoverable),
                False if transient.
        """
        err_str = str(error).lower()

        # Cas 1 : Modèle inexistant dans le catalogue Google (404)
        if any(p in err_str for p in NOT_FOUND_PATTERNS):
            self._unsupported_models.add(model)
            self._cooldown_until.pop(model, None)
            print(
                f"🚫 [CircuitBreaker] Modèle inexistant '{model}' (404), "
                "écarté définitivement."
            )
            return True

        # Cas 2 : Quota journalier dépassé (RPD 429)
        if any(p in err_str for p in DAILY_QUOTA_PATTERNS):
            self._exhausted_models.add(model)
            self._cooldown_until.pop(model, None)
            print(
                f"🛑 [CircuitBreaker] Quota journalier atteint pour '{model}', "
                "mis en quarantaine pour le reste du cycle."
            )
            return True

        # Erreur transitoire (ex: 503 ou rate limit par minute)
        return False

    def record_transient_exhaustion(
        self,
        model: str,
        cooldown_seconds: float = TRANSIENT_COOLDOWN_SECONDS,
    ) -> None:
        """Place an overloaded model on temporary cooldown after failed retries.

        Args:
            model: Overloaded model identifier.
            cooldown_seconds: Pause duration in seconds before retrying it.
        """
        if model in self._exhausted_models or model in self._unsupported_models:
            return
        self._cooldown_until[model] = time.monotonic() + cooldown_seconds
        print(
            f"⏸️ [CircuitBreaker] Modèle '{model}' surchargé (503/504/RPM), "
            f"mis en pause pendant {int(cooldown_seconds)}s."
        )

    def reset(self) -> None:
        """Reset all quarantined models and active cooldown timers."""
        self._exhausted_models.clear()
        self._unsupported_models.clear()
        self._cooldown_until.clear()


# Instance singleton globale partagée
_GLOBAL_BREAKER = ModelCircuitBreaker()


def get_circuit_breaker() -> ModelCircuitBreaker:
    """Access the shared global ModelCircuitBreaker instance.

    Returns:
        ModelCircuitBreaker: Global singleton circuit breaker.
    """
    return _GLOBAL_BREAKER


async def generate_content_with_cascade(
    client: genai.Client,
    models_cascade: list[str],
    contents: Any,
    config: types.GenerateContentConfig,
    caller_tag: str,
    verbose: bool = True,
) -> Any:
    """Invoke Gemini generate_content across a resilient model cascade.

    Filters out quarantined or cooled-down models, performs bounded fast
    retries on transient spikes, and records permanent or cooldown failures.

    Args:
        client: Configured Google GenAI client.
        models_cascade: Ordered list of candidate model IDs.
        contents: Prompt text or multimodal payload.
        config: Generation configuration including schema and temperature.
        caller_tag: Short component label for diagnostic logs.
        verbose: Whether to log fallback messages on errors.

    Returns:
        Any: Valid non-empty GenAI response object.

    Raises:
        RuntimeError: When all models fail or none are currently eligible.
    """
    breaker = get_circuit_breaker()
    models_to_try = breaker.filter_available_models(models_cascade)

    if not models_to_try:
        raise RuntimeError(
            "All configured Gemini models are currently "
            "quarantined or on cooldown."
        )

    last_err: Exception | None = None
    for current_model in models_to_try:
        for attempt in range(TRANSIENT_MAX_ATTEMPTS):
            try:
                response = await client.aio.models.generate_content(
                    model=current_model,
                    contents=contents,
                    config=config,
                )
                has_parsed = (
                    hasattr(response, "parsed") and response.parsed is not None
                )
                has_text = bool(getattr(response, "text", None))
                if has_parsed or has_text:
                    return response

                raise RuntimeError("Gemini returned an empty response body.")

            except Exception as err:
                last_err = err
                if breaker.record_failure(current_model, err):
                    # Modèle mort ou inexistant : bascule immédiate sans délai
                    break

                if is_transient_error(err):
                    if attempt < TRANSIENT_MAX_ATTEMPTS - 1:
                        await asyncio.sleep(get_retry_delay(attempt))
                        continue
                    # Retries épuisés sur surcharge : cooldown temporaire
                    breaker.record_transient_exhaustion(current_model)
                    break

                if verbose:
                    print(
                        f"⚠️ [{caller_tag}] Échec sur '{current_model}' "
                        f"({err}), bascule sur le modèle suivant..."
                    )
                break

    raise RuntimeError(
        f"Failed after Gemini cascade attempts: {last_err}"
    )
