from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PROJECT_NAME: str = "Factus Challenge API"
    API_V1_STR: str = "/api/v1"
    # Default to sqlite for easy local testing if postgres not available, but structure implies postgres
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/factus_db"
    SECRET_KEY: str = "changethis"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
    )

settings = Settings()
