from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db: str = "somnia"
    newsflash_api_key: str = ""
    newsflash_base_url: str = "https://newsflash.sh"
    use_fake_models: bool = True
    enable_gemma: bool = True
    max_sync_analyze: int = 5
    sync_ttl_minutes: int = 15
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    mlflow_tracking_uri: str = ""
    mlflow_experiment_name: str = "somnia-live-inference"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
