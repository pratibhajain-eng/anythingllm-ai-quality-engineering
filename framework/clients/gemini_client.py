"""Direct Gemini client for structured LLM evaluation."""

import logging
import time

from google import genai
from google.genai import types, errors

from framework.evaluation.judge_models import JudgeResult


logger = logging.getLogger(__name__)


class GeminiProviderError(RuntimeError):

    def __init__(
        self,
        error_type: str,
        status_code: int,
        attempts: int,
    ) -> None:

        self.error_type = error_type
        self.status_code = status_code
        self.attempts = attempts

        super().__init__(
            f"{error_type}: HTTP {status_code} "
            f"after {attempts} attempt(s)"
        )


class GeminiClient:

    RETRYABLE_STATUS_CODES = {500, 502, 503, 504}

    def __init__(
        self,
        api_key: str,
        model: str,
        max_attempts: int = 3,
        initial_delay: float = 1.0,
    ) -> None:

        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

        if initial_delay < 0:
            raise ValueError("initial_delay cannot be negative")

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(
                    attempts=1,
                ),
            ),
        )

        self.model = model
        self.max_attempts = max_attempts
        self.initial_delay = initial_delay

    @staticmethod
    def classify_error(status_code: int) -> str:

        if status_code == 503:
            return "PROVIDER_UNAVAILABLE"

        if status_code in {500, 502, 504}:
            return "PROVIDER_SERVER_ERROR"

        if status_code == 429:
            return "QUOTA_OR_RATE_LIMIT"

        if status_code in {401, 403}:
            return "PROVIDER_AUTHENTICATION_ERROR"

        if status_code == 404:
            return "MODEL_NOT_FOUND"

        if status_code == 400:
            return "INVALID_REQUEST"

        return "UNKNOWN_PROVIDER_ERROR"

    def evaluate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> JudgeResult:

        for attempt in range(1, self.max_attempts + 1):

            try:

                response = self.client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.0,
                        max_output_tokens=4096,
                        response_mime_type="application/json",
                        response_json_schema=(
                            JudgeResult.model_json_schema()
                        ),
                    ),
                )

                if not response.text:
                    raise RuntimeError(
                        "Gemini returned no judge response"
                    )

                return JudgeResult.model_validate_json(
                    response.text
                )

            except errors.APIError as exc:

                status_code = exc.code
                error_type = self.classify_error(status_code)

                retryable = (
                    status_code in self.RETRYABLE_STATUS_CODES
                )

                if not retryable or attempt == self.max_attempts:

                    logger.error(
                        "Gemini evaluation failed: %s, "
                        "HTTP %s, attempt %s/%s",
                        error_type,
                        status_code,
                        attempt,
                        self.max_attempts,
                    )

                    raise GeminiProviderError(
                        error_type=error_type,
                        status_code=status_code,
                        attempts=attempt,
                    ) from None

                delay = self.initial_delay * (2 ** (attempt - 1))

                logger.warning(
                    "Gemini evaluation retry: %s, "
                    "HTTP %s, attempt %s/%s, "
                    "retrying in %.1f seconds",
                    error_type,
                    status_code,
                    attempt,
                    self.max_attempts,
                    delay,
                )

                time.sleep(delay)

    def close(self) -> None:
        self.client.close()