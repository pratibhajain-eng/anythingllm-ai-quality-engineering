"""Direct Gemini client for structured LLM evaluation."""

from google import genai
from google.genai import types

from framework.evaluation.judge_models import JudgeResult


class GeminiClient:

    def __init__(self, api_key: str, model: str) -> None:
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def evaluate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> JudgeResult:

        response = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,
                max_output_tokens=4096,
                response_mime_type="application/json",
                response_json_schema=JudgeResult.model_json_schema(),
            ),
        )

        if not response.text:
            raise RuntimeError(
                "Gemini returned no judge response"
            )

        return JudgeResult.model_validate_json(
            response.text
        )

    def close(self) -> None:
        self.client.close()