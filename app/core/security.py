from datetime import datetime, timedelta
from typing import Any, Union

def create_access_token(subject: Union[str, Any], expires_delta: timedelta = None) -> str:
    # Placeholder for JWT generation logic
    return "mock_access_token"

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return plain_password == hashed_password

def get_password_hash(password: str) -> str:
    return f"hashed_{password}"
