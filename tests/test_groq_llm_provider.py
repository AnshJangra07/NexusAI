import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pydantic import SecretStr

from backend.app.core.config import settings
from backend.app.core.exceptions import ConfigurationError
from backend.app.llms import GroqLLMProvider, get_llm_provider


class GroqLLMProviderTests(unittest.TestCase):
   @patch("backend.app.llms.groq_provider.Groq")
   def test_generate_uses_groq_chat_completion(
      self,
      groq_client_class: Mock,
   ) -> None:
      client = Mock()
      client.chat.completions.create.return_value = SimpleNamespace(
         choices=[
            SimpleNamespace(
               message=SimpleNamespace(content="  Groq response  "),
               finish_reason="stop",
            )
         ]
      )
      groq_client_class.return_value = client

      with (
         patch.object(settings, "groq_api_key", SecretStr("test-key")),
         patch.object(settings, "groq_llm_model", "test-model"),
      ):
         provider = GroqLLMProvider()

      result = provider.generate(
         system_prompt="  system prompt  ",
         user_prompt="  user prompt  ",
      )

      self.assertEqual(result, "Groq response")
      client.chat.completions.create.assert_called_once_with(
         model="test-model",
         messages=[
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "user prompt"},
         ],
         max_tokens=settings.groq_llm_max_output_tokens,
         temperature=settings.groq_llm_temperature,
      )
      provider.close()
      client.close.assert_called_once_with()

   @patch("backend.app.llms.groq_provider.Groq")
   def test_missing_api_key_raises_configuration_error(
      self,
      groq_client_class: Mock,
   ) -> None:
      with patch.object(settings, "groq_api_key", None):
         with self.assertRaises(ConfigurationError):
            GroqLLMProvider()

      groq_client_class.assert_not_called()

   @patch("backend.app.llms.factory.GroqLLMProvider")
   def test_factory_selects_groq(
      self,
      groq_provider_class: Mock,
   ) -> None:
      expected_provider = object()
      groq_provider_class.return_value = expected_provider

      with patch.object(settings, "llm_provider", "groq"):
         provider = get_llm_provider()

      self.assertIs(provider, expected_provider)
      groq_provider_class.assert_called_once_with()


if __name__ == "__main__":
   unittest.main()
