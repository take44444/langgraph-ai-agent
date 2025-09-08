from pydantic_settings import BaseSettings, SettingsConfigDict
import os

class Settings(BaseSettings):
  model_config = SettingsConfigDict(
    env_file=".env",
    env_file_encoding="utf-8",
  )

  LANGFUSE_PUBLIC_KEY: str
  LANGFUSE_SECRET_KEY: str
  LANGFUSE_HOST: str

  OPENAI_API_KEY: str

  def __init__(self, **values):
    super().__init__(**values)
    self._set_env_variables()

  def _set_env_variables(self):
    for key in self.__annotations__.keys():
      if key.isupper():
        os.environ[key] = getattr(self, key)
